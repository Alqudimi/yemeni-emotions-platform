"""SOTA v2.0 GPU Trainer for Yemeni Multi-Emotion Transformers & QLoRA LLMs.

Full SOTA Training Stack:
- Misar-inspired Tokenizer-Adaptive Dialect-Preserving Preprocessing (zero-UNK emoji preservation)
- Head+Tail truncation (first 128 + last 64 tokens) for both Encoders & Causal LLMs
- Length-bucketed dynamic batching (padded to multiple of 8 for Tesla T4 Tensor Cores)
- Rare-Class Soft Oversampling + Dynamic Token Masking (boosts surprise/fear/gratitude without memorization)
- Class-Balanced Focal Loss + Label Smoothing + Hybrid ASL/BCE + SupCon Contrastive Learning + Rubric Consistency
- Adversarial Training: FGM (Fast Gradient Method on embeddings) & AWP (Adversarial Weight Perturbation)
- PEFT LoRA & 4-bit NF4 QLoRA support with optional top-layer unfreezing
- Layer-wise Learning Rate Decay (LLRD) + Cosine Warmup Scheduler + FP16 AMP + Gradient Clipping
- Exponential Moving Average (EMA) weights evaluated alongside RAW weights
- Early Stopping + Balanced Composite Best Checkpoint (`safetensors`) + Val/Test logit export

Author: Abdulaziz mohammed Alqudimi (Alqudimi)
Email: abodx1234freey@gmail.com
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save
from scipy.special import expit
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from .config import LABEL_COLS, MODELS_DIR, NUM_LABELS, REPORTS_DIR
from .data_loader import extract_targets, get_dataset_fingerprint, load_splits
from .evaluation import evaluate_predictions, format_metrics_summary
from .losses import JointYemeniEmotionLoss, compute_effective_class_weights
from .modeling import YemeniEmotionDualHeadModel, build_llrd_param_groups
from .postprocessing import (
    apply_primary_postproc,
    apply_temperature,
    compute_class_log_priors,
    fuse_multi_probs,
    optimize_postprocessing,
)
from .preprocessing import MisarTokenizerAdapter


@dataclass
class TrainConfig:
    backbone: str
    run_name: str
    max_length: int = 192
    head_tokens: int = 128
    epochs: int = 4
    batch_size: int = 64
    eval_batch_size: int = 128
    grad_accum: int = 1
    encoder_lr: float = 2.5e-5
    head_lr: float = 1.5e-4
    weight_decay: float = 0.01
    llrd_decay: float = 0.92
    warmup_ratio: float = 0.08
    # Loss & imbalance engineering
    focal_gamma: float = 1.5
    label_smoothing: float = 0.05
    multilabel_weight: float = 1.5
    asl_ratio: float = 0.45
    consistency_weight: float = 0.25
    supcon_weight: float = 0.15
    supcon_temperature: float = 0.07
    cb_beta: float = 0.999
    cb_power: float = 0.30
    cb_max_ratio: float = 4.0
    # Rare-class soft oversampling + token-dropout regularization
    rare_min_samples: int = 650
    rare_token_drop_prob: float = 0.06
    # Adversarial training (none | fgm | awp)
    adv_mode: str = "fgm"
    adv_eps: float = 0.5
    adv_lr: float = 1e-4
    adv_start_epoch: int = 2
    adv_prob: float = 0.5
    # PEFT LoRA / QLoRA
    use_lora: bool = False
    use_qlora: bool = False
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    unfreeze_top_layers: int = 0
    # Optimization, EMA & Early Stopping
    ema_decay: float = 0.999
    gradient_checkpointing: bool = False
    evals_per_epoch: int = 2
    early_stop_patience: int = 3
    seed: int = 42
    num_workers: int = 2


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tokenize_head_tail(
    texts: list[str],
    tokenizer: Any,
    max_length: int = 192,
    head_tokens: int = 128,
) -> list[list[int]]:
    """Fast batch tokenization with Head+Tail truncation for both Encoders and Causal LLMs."""
    bos_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    eos_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    n_special = (1 if bos_id is not None else 0) + (1 if eos_id is not None else 0)
    max_body = max(8, max_length - n_special)
    head_len = min(head_tokens, max_body)
    tail_len = max(0, max_body - head_len)

    encoded: list[list[int]] = []
    chunk_size = 8192
    for start in range(0, len(texts), chunk_size):
        batch = texts[start : start + chunk_size]
        out = tokenizer(
            batch,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )["input_ids"]
        for ids in out:
            if len(ids) == 0:
                ids = [tokenizer.unk_token_id or 0]
            if len(ids) > max_body:
                ids = ids[:head_len] + (ids[-tail_len:] if tail_len > 0 else [])
            seq: list[int] = []
            if bos_id is not None:
                seq.append(bos_id)
            seq.extend(ids)
            if eos_id is not None:
                seq.append(eos_id)
            encoded.append(seq)
    return encoded


def build_rare_oversampled_indices(
    y_primary: np.ndarray,
    min_samples: int = 650,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Gently oversample ultra-rare primary classes (e.g. surprise 161->644, fear 397->794).

    Returns (indices, is_augmented_copy_mask) so augmented copies receive mild token dropout
    during training and never cause overfitting/memorization.
    """
    n = len(y_primary)
    base_idx = np.arange(n, dtype=np.int64)
    base_aug = np.zeros(n, dtype=np.bool_)

    if min_samples <= 0:
        return base_idx, base_aug

    rng = np.random.default_rng(seed)
    extra_idx_list: list[np.ndarray] = []
    counts = np.bincount(y_primary, minlength=NUM_LABELS)
    for c in range(NUM_LABELS):
        cnt = int(counts[c])
        if 0 < cnt < min_samples:
            needed = min_samples - cnt
            cls_indices = np.where(y_primary == c)[0]
            sampled = rng.choice(cls_indices, size=needed, replace=True)
            extra_idx_list.append(sampled)

    if not extra_idx_list:
        return base_idx, base_aug

    extra_idx = np.concatenate(extra_idx_list, axis=0)
    all_idx = np.concatenate([base_idx, extra_idx], axis=0)
    all_aug = np.concatenate([base_aug, np.ones(len(extra_idx), dtype=np.bool_)], axis=0)
    return all_idx, all_aug


class PreTokenizedEmotionDataset(Dataset):
    def __init__(
        self,
        input_ids_list: list[list[int]],
        primary_labels: np.ndarray,
        multi_labels: np.ndarray,
        is_augmented: np.ndarray | None = None,
        mask_token_id: int | None = None,
        token_drop_prob: float = 0.0,
    ) -> None:
        self.input_ids_list = input_ids_list
        self.primary_labels = primary_labels
        self.multi_labels = multi_labels
        self.is_augmented = is_augmented
        self.mask_token_id = mask_token_id
        self.token_drop_prob = token_drop_prob
        self.lengths = np.array([len(x) for x in input_ids_list], dtype=np.int32)

    def __len__(self) -> int:
        return len(self.input_ids_list)

    def __getitem__(self, idx: int) -> tuple[list[int], int, np.ndarray]:
        seq = self.input_ids_list[idx]
        if (
            self.token_drop_prob > 0.0
            and self.is_augmented is not None
            and self.is_augmented[idx]
            and len(seq) > 5
        ):
            # Mild random token dropout/masking on oversampled rare-class copies for generalization
            new_seq = [seq[0]]
            for tok in seq[1:-1]:
                if random.random() < self.token_drop_prob:
                    if self.mask_token_id is not None:
                        new_seq.append(self.mask_token_id)
                else:
                    new_seq.append(tok)
            new_seq.append(seq[-1])
            seq = new_seq
        return (seq, int(self.primary_labels[idx]), self.multi_labels[idx])


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Randomized length-bucketed batching minimizing padding waste on GPU."""

    def __init__(
        self,
        lengths: np.ndarray,
        batch_size: int,
        mega_batch_mult: int = 50,
        seed: int = 42,
    ) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.mega_size = batch_size * mega_batch_mult
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        indices = rng.permutation(len(self.lengths))
        batches: list[list[int]] = []
        for start in range(0, len(indices), self.mega_size):
            mega = indices[start : start + self.mega_size]
            order = np.argsort(self.lengths[mega])
            sorted_mega = mega[order]
            for bstart in range(0, len(sorted_mega), self.batch_size):
                batches.append(sorted_mega[bstart : bstart + self.batch_size].tolist())
        rng.shuffle(batches)
        for b in batches:
            yield b

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)


def make_collate_fn(pad_token_id: int):
    def collate(batch: list[tuple[list[int], int, np.ndarray]]) -> dict[str, torch.Tensor]:
        ids_list, prims, multis = zip(*batch)
        max_len = max(len(x) for x in ids_list)
        max_len = ((max_len + 7) // 8) * 8
        bsz = len(ids_list)

        input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        for i, seq in enumerate(ids_list):
            L = len(seq)
            input_ids[i, :L] = torch.tensor(seq, dtype=torch.long)
            attention_mask[i, :L] = 1

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "primary_labels": torch.tensor(prims, dtype=torch.long),
            "multi_labels": torch.tensor(np.stack(multis), dtype=torch.float32),
        }

    return collate


class FGM:
    """Fast Gradient Method (Miyato et al.) adversarial perturbation on word embeddings."""

    def __init__(self, model: YemeniEmotionDualHeadModel, epsilon: float = 0.5) -> None:
        self.model = model
        self.epsilon = epsilon
        self.backup: dict[str, torch.Tensor] = {}

    def attack(self) -> bool:
        emb_mod = self.model.get_embedding_module()
        if emb_mod is None or not hasattr(emb_mod, "weight"):
            return False
        w = emb_mod.weight
        if not w.requires_grad or w.grad is None:
            return False
        norm = torch.norm(w.grad.float())
        if norm != 0 and not torch.isnan(norm) and not torch.isinf(norm):
            self.backup["emb"] = w.data.clone()
            r_at = (self.epsilon * w.grad.float() / norm).to(w.dtype)
            w.data.add_(r_at)
            return True
        return False

    def restore(self) -> None:
        if "emb" in self.backup:
            emb_mod = self.model.get_embedding_module()
            if emb_mod is not None and hasattr(emb_mod, "weight"):
                emb_mod.weight.data.copy_(self.backup["emb"])
            self.backup.clear()


class AWP:
    """Adversarial Weight Perturbation (Wu et al., NeurIPS 2020) for flat loss minima."""

    def __init__(
        self,
        model: nn.Module,
        adv_param: str = "weight",
        adv_lr: float = 1e-4,
        adv_eps: float = 1e-2,
    ) -> None:
        self.model = model
        self.adv_param = adv_param
        self.adv_lr = adv_lr
        self.adv_eps = adv_eps
        self.backup: dict[str, torch.Tensor] = {}

    def attack(self) -> bool:
        e = 1e-6
        attacked = False
        for name, param in self.model.named_parameters():
            if (
                param.requires_grad
                and param.grad is not None
                and self.adv_param in name
                and "LayerNorm" not in name
                and "layer_norm" not in name
                and "embeddings" not in name
            ):
                norm1 = torch.norm(param.grad.float())
                norm2 = torch.norm(param.data.detach().float())
                if norm1 != 0 and not torch.isnan(norm1) and not torch.isinf(norm1):
                    self.backup[name] = param.data.clone()
                    r_at = self.adv_lr * param.grad.float() / (norm1 + e) * (norm2 + e)
                    # Clip perturbation magnitude relative to weight norm
                    max_delta = self.adv_eps * (norm2 + e)
                    r_norm = torch.norm(r_at)
                    if r_norm > max_delta:
                        r_at = r_at * (max_delta / (r_norm + e))
                    param.data.add_(r_at.to(param.dtype))
                    attacked = True
        return attacked

    def restore(self) -> None:
        for name, param in self.model.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup.clear()


class ModelEMA:
    """Exponential Moving Average of trainable parameters for smoother, stronger minima."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {}
        self.backup: dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.detach().clone().float()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].mul_(d).add_(param.detach().float(), alpha=1.0 - d)

    def apply_shadow(self, model: nn.Module) -> None:
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.detach().clone()
                param.data.copy_(self.shadow[name].to(param.dtype))

    def restore(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    prim_chunks: list[np.ndarray] = []
    mult_chunks: list[np.ndarray] = []
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(input_ids=input_ids, attention_mask=attention_mask)
        prim_chunks.append(out["primary_logits"].float().cpu().numpy())
        mult_chunks.append(out["multi_logits"].float().cpu().numpy())
    return np.concatenate(prim_chunks, axis=0), np.concatenate(mult_chunks, axis=0)


def compute_composite_score(metrics: dict[str, Any]) -> float:
    """Balanced multi-emotion composite score rewarding both overall accuracy and all-13-class Macro-F1."""
    p = metrics["primary"]
    m = metrics["multilabel"]
    return float(
        0.35 * p["accuracy"]
        + 0.25 * p["macro_f1"]
        + 0.20 * m["micro_f1"]
        + 0.20 * m["macro_f1"]
    )


def train_dual_head_model(cfg: TrainConfig) -> dict[str, Any]:
    t0 = time.time()
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = MODELS_DIR / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*88}")
    print(
        f"Training SOTA v2.0 Model | run={cfg.run_name} | backbone={cfg.backbone}\n"
        f"  LoRA={cfg.use_lora} QLoRA={cfg.use_qlora} | Focal(g={cfg.focal_gamma}, ls={cfg.label_smoothing}) "
        f"| SupCon={cfg.supcon_weight} | Adv={cfg.adv_mode}(eps={cfg.adv_eps}) | RareMin={cfg.rare_min_samples}"
    )
    print(f"{'='*88}")

    ds_fp = get_dataset_fingerprint()
    splits = load_splits()
    y_train_p, y_train_m = extract_targets(splits["train"])
    y_val_p, y_val_m = extract_targets(splits["validation"])
    y_test_p, y_test_m = extract_targets(splits["test"])
    train_log_priors = compute_class_log_priors(y_train_p)

    tokenizer = AutoTokenizer.from_pretrained(cfg.backbone, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    # Misar-inspired Tokenizer-Adaptive Dialect Preprocessing
    misar = MisarTokenizerAdapter(tokenizer)
    print(
        f"Misar Tokenizer Adapter built: native_kept={misar.stats['native_kept']}, "
        f"mapped_emoji={misar.stats['mapped_to_emoji']}, mapped_arabic={misar.stats['mapped_to_arabic']}"
    )

    print(f"Misar-cleaning & pre-tokenizing {len(y_train_p):,} train / {len(y_val_p):,} val / {len(y_test_p):,} test texts...")
    t_tok = time.time()
    tr_texts = misar.clean_batch(splits["train"]["original_text"].tolist())
    va_texts = misar.clean_batch(splits["validation"]["original_text"].tolist())
    te_texts = misar.clean_batch(splits["test"]["original_text"].tolist())

    tr_ids = tokenize_head_tail(tr_texts, tokenizer, cfg.max_length, cfg.head_tokens)
    va_ids = tokenize_head_tail(va_texts, tokenizer, cfg.max_length, cfg.head_tokens)
    te_ids = tokenize_head_tail(te_texts, tokenizer, cfg.max_length, cfg.head_tokens)
    print(
        f"Tokenized in {time.time() - t_tok:.1f}s | "
        f"train mean_len={np.mean([len(x) for x in tr_ids]):.1f}, p95={np.percentile([len(x) for x in tr_ids], 95):.0f}"
    )

    # Gentle rare-class soft oversampling with token dropout on augmented copies
    os_idx, is_aug = build_rare_oversampled_indices(y_train_p, min_samples=cfg.rare_min_samples, seed=cfg.seed)
    tr_ids_os = [tr_ids[i] for i in os_idx]
    y_train_p_os = y_train_p[os_idx]
    y_train_m_os = y_train_m[os_idx]
    print(f"Rare-class soft oversampling: {len(y_train_p):,} -> {len(y_train_p_os):,} train rows (+{int(is_aug.sum())} augmented copies)")

    train_ds = PreTokenizedEmotionDataset(
        tr_ids_os,
        y_train_p_os,
        y_train_m_os,
        is_augmented=is_aug,
        mask_token_id=tokenizer.mask_token_id,
        token_drop_prob=cfg.rare_token_drop_prob,
    )
    val_ds = PreTokenizedEmotionDataset(va_ids, y_val_p, y_val_m)
    test_ds = PreTokenizedEmotionDataset(te_ids, y_test_p, y_test_m)

    val_order = np.argsort(val_ds.lengths)
    val_inv_order = np.argsort(val_order)
    test_order = np.argsort(test_ds.lengths)
    test_inv_order = np.argsort(test_order)

    val_sorted_ds = PreTokenizedEmotionDataset(
        [va_ids[i] for i in val_order], y_val_p[val_order], y_val_m[val_order]
    )
    test_sorted_ds = PreTokenizedEmotionDataset(
        [te_ids[i] for i in test_order], y_test_p[test_order], y_test_m[test_order]
    )

    collate_fn = make_collate_fn(pad_id)
    batch_sampler = LengthBucketBatchSampler(
        train_ds.lengths, batch_size=cfg.batch_size, seed=cfg.seed
    )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=batch_sampler,
        num_workers=cfg.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_sorted_ds,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_sorted_ds,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    model = YemeniEmotionDualHeadModel(
        backbone_name=cfg.backbone,
        num_labels=NUM_LABELS,
        gradient_checkpointing=cfg.gradient_checkpointing,
        use_lora=cfg.use_lora,
        use_qlora=cfg.use_qlora,
        lora_r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        unfreeze_top_layers=cfg.unfreeze_top_layers,
    )
    if not cfg.use_qlora:
        model = model.to(device)
    else:
        # Move non-quantized pooling & heads onto CUDA device
        for mod_name in ("layer_pool", "attn_pool", "fusion", "dropouts", "primary_head", "multi_head", "proj_head"):
            getattr(model, mod_name).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model loaded: {total_params / 1e6:.2f}M total | {trainable_params / 1e6:.2f}M trainable ({100*trainable_params/total_params:.1f}%)")

    # Class-balanced weighting for Primary CB-Focal+LS & Multi-label BCE
    prim_counts = np.bincount(y_train_p, minlength=NUM_LABELS)
    cb_weights = compute_effective_class_weights(
        prim_counts, beta=cfg.cb_beta, power=cfg.cb_power, max_ratio=cfg.cb_max_ratio
    )
    primary_class_weight = torch.tensor(cb_weights, dtype=torch.float32, device=device)
    print(f"Primary CB-Focal class weights: min={cb_weights.min():.2f}, max={cb_weights.max():.2f} (surprise={cb_weights[9]:.2f}, fear={cb_weights[10]:.2f})")

    pos_counts = y_train_m.sum(axis=0)
    neg_counts = len(y_train_m) - pos_counts
    raw_ratio = np.clip(neg_counts / np.maximum(pos_counts, 1.0), 1.0, 1000.0)
    dampened_pos_weight = torch.tensor(
        np.clip(np.power(raw_ratio, 0.28), 1.0, 6.0), dtype=torch.float32, device=device
    )

    criterion = JointYemeniEmotionLoss(
        focal_gamma=cfg.focal_gamma,
        label_smoothing=cfg.label_smoothing,
        multilabel_weight=cfg.multilabel_weight,
        asl_ratio=cfg.asl_ratio,
        consistency_weight=cfg.consistency_weight,
        supcon_weight=cfg.supcon_weight,
        supcon_temperature=cfg.supcon_temperature,
        pos_weight=dampened_pos_weight,
        primary_class_weight=primary_class_weight,
    )

    param_groups = build_llrd_param_groups(
        model,
        encoder_lr=cfg.encoder_lr,
        head_lr=cfg.head_lr,
        weight_decay=cfg.weight_decay,
        llrd_decay=cfg.llrd_decay,
    )
    optimizer = torch.optim.AdamW(param_groups, eps=1e-6)

    steps_per_epoch = math.ceil(len(train_loader) / cfg.grad_accum)
    total_steps = steps_per_epoch * cfg.epochs
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", init_scale=2**14)
    ema = ModelEMA(model, decay=cfg.ema_decay)

    adv_helper: FGM | AWP | None = None
    if cfg.adv_mode == "fgm":
        adv_helper = FGM(model, epsilon=cfg.adv_eps)
    elif cfg.adv_mode == "awp":
        adv_helper = AWP(model, adv_lr=cfg.adv_lr, adv_eps=cfg.adv_eps)

    best_score = -1.0
    no_improve_evals = 0
    stop_early = False
    best_ckpt_path = run_dir / "model.safetensors"
    history: list[dict[str, Any]] = []
    global_step = 0
    eval_interval_batches = max(1, len(train_loader) // cfg.evals_per_epoch)

    def _run_val(tag: str) -> bool:
        nonlocal best_score, no_improve_evals
        raw_vp, raw_vm = predict_logits(model, val_loader, device)
        raw_vp, raw_vm = raw_vp[val_inv_order], raw_vm[val_inv_order]
        raw_m = evaluate_predictions(
            y_val_p, y_val_m, apply_temperature(raw_vp, 1.0), expit(raw_vm)
        )
        raw_score = compute_composite_score(raw_m)

        ema.apply_shadow(model)
        ema_vp, ema_vm = predict_logits(model, val_loader, device)
        ema_vp, ema_vm = ema_vp[val_inv_order], ema_vm[val_inv_order]
        ema_m = evaluate_predictions(
            y_val_p, y_val_m, apply_temperature(ema_vp, 1.0), expit(ema_vm)
        )
        ema_score = compute_composite_score(ema_m)

        chosen_is_ema = ema_score >= raw_score
        chosen_score = ema_score if chosen_is_ema else raw_score
        chosen_m = ema_m if chosen_is_ema else raw_m

        print(
            f"  [VAL {tag}] {'EMA' if chosen_is_ema else 'RAW'} | "
            f"Composite={chosen_score*100:.2f} | "
            f"PrimAcc={chosen_m['primary']['accuracy']*100:.2f}% | "
            f"PrimMacroF1={chosen_m['primary']['macro_f1']*100:.2f}% | "
            f"ML-MicroF1={chosen_m['multilabel']['micro_f1']*100:.2f}% | "
            f"ML-MacroF1={chosen_m['multilabel']['macro_f1']*100:.2f}% | "
            f"Surp={chosen_m['per_class']['surprise']['primary_f1']*100:.1f}% "
            f"Fear={chosen_m['per_class']['fear_anxiety']['primary_f1']*100:.1f}%"
        )

        if chosen_score > best_score + 1e-5:
            best_score = chosen_score
            no_improve_evals = 0
            if not chosen_is_ema:
                ema.restore(model)
            state_cpu = model.trainable_state_dict()
            safetensors_save(state_cpu, str(best_ckpt_path))
            print(f"  >>> New BEST checkpoint saved ({'EMA' if chosen_is_ema else 'RAW'}): composite={best_score*100:.3f}")
            if chosen_is_ema:
                ema.restore(model)
        else:
            no_improve_evals += 1
            ema.restore(model)
            print(f"  [EarlyStop] No improvement ({no_improve_evals}/{cfg.early_stop_patience})")

        history.append(
            {
                "tag": tag,
                "used_ema": chosen_is_ema,
                "composite": round(chosen_score, 5),
                "primary_acc": chosen_m["primary"]["accuracy"],
                "primary_macro_f1": chosen_m["primary"]["macro_f1"],
                "ml_micro_f1": chosen_m["multilabel"]["micro_f1"],
                "ml_macro_f1": chosen_m["multilabel"]["macro_f1"],
                "ml_elem_acc": chosen_m["multilabel"]["element_accuracy"],
            }
        )
        model.train()
        return no_improve_evals >= cfg.early_stop_patience

    for epoch in range(1, cfg.epochs + 1):
        if stop_early:
            break
        batch_sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        ep_t0 = time.time()
        running_loss = 0.0
        running_supcon = 0.0
        running_steps = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            p_tgt = batch["primary_labels"].to(device, non_blocking=True)
            m_tgt = batch["multi_labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                losses = criterion(
                    out["primary_logits"],
                    out["multi_logits"],
                    p_tgt,
                    m_tgt,
                    proj_embeddings=out["proj_embeddings"],
                )
                loss = losses["loss"] / cfg.grad_accum

            scaler.scale(loss).backward()
            running_loss += float(losses["loss"].item())
            running_supcon += float(losses["loss_supcon"].item())
            running_steps += 1

            # Adversarial step (FGM or AWP) applied cleanly on micro-batch when active
            if (
                adv_helper is not None
                and epoch >= cfg.adv_start_epoch
                and (cfg.adv_prob >= 1.0 or random.random() < cfg.adv_prob)
            ):
                if adv_helper.attack():
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        out_adv = model(input_ids=input_ids, attention_mask=attention_mask)
                        losses_adv = criterion(
                            out_adv["primary_logits"],
                            out_adv["multi_logits"],
                            p_tgt,
                            m_tgt,
                            proj_embeddings=out_adv["proj_embeddings"],
                        )
                        loss_adv = (0.5 * losses_adv["loss"]) / cfg.grad_accum
                    scaler.scale(loss_adv).backward()
                    adv_helper.restore()

            if step_idx % cfg.grad_accum == 0 or step_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() >= old_scale:
                    scheduler.step()
                    ema.update(model)
                    global_step += 1

            if step_idx % 400 == 0 or step_idx == len(train_loader):
                elapsed = time.time() - ep_t0
                sps = (step_idx * cfg.batch_size) / max(elapsed, 1e-6)
                lr_now = scheduler.get_last_lr()[-1]
                print(
                    f"Epoch {epoch}/{cfg.epochs} | Batch {step_idx:4d}/{len(train_loader)} | "
                    f"Loss={running_loss / max(running_steps, 1):.4f} (SupCon={running_supcon / max(running_steps, 1):.3f}) | "
                    f"LR={lr_now:.2e} | {sps:.0f} samples/s | {elapsed:.0f}s"
                )

            if step_idx % eval_interval_batches == 0 and step_idx < len(train_loader):
                if _run_val(f"ep{epoch}.mid"):
                    print(f"  [EarlyStop] Triggered after ep{epoch}.mid!")
                    stop_early = True
                    break

        if not stop_early:
            if _run_val(f"ep{epoch}.end"):
                print(f"  [EarlyStop] Triggered after ep{epoch}.end!")
                stop_early = True

    print("\nLoading best checkpoint for final calibration, logit-adjustment, threshold tuning, and TEST evaluation...")
    best_state = safetensors_load(str(best_ckpt_path))
    model.load_trainable_state_dict(best_state)
    if not cfg.use_qlora:
        model.to(device)

    val_p_logits, val_m_logits = predict_logits(model, val_loader, device)
    val_p_logits, val_m_logits = val_p_logits[val_inv_order], val_m_logits[val_inv_order]

    test_p_logits, test_m_logits = predict_logits(model, test_loader, device)
    test_p_logits, test_m_logits = test_p_logits[test_inv_order], test_m_logits[test_inv_order]

    postproc = optimize_postprocessing(
        val_p_logits,
        val_m_logits,
        y_val_p,
        y_val_m,
        class_log_priors=train_log_priors,
        tune_logit_adjust=True,
    )
    th = np.array(postproc["thresholds"], dtype=np.float32)
    tau = float(postproc["logit_adjust_tau"])
    temp = float(postproc["temperature"])
    alpha = float(postproc["fusion_alpha"])

    val_cal_p = apply_temperature(val_p_logits, temp)
    val_adj_p = apply_primary_postproc(val_p_logits, temp, tau, train_log_priors)
    val_m_probs = fuse_multi_probs(val_cal_p, expit(val_m_logits), alpha=alpha)
    val_metrics = evaluate_predictions(y_val_p, y_val_m, val_adj_p, val_m_probs, thresholds=th)

    test_cal_p = apply_temperature(test_p_logits, temp)
    test_adj_p = apply_primary_postproc(test_p_logits, temp, tau, train_log_priors)
    test_m_probs = fuse_multi_probs(test_cal_p, expit(test_m_logits), alpha=alpha)
    test_metrics = evaluate_predictions(y_test_p, y_test_m, test_adj_p, test_m_probs, thresholds=th)

    print("\n" + "=" * 88)
    print(f"PostProc fitted on VAL: T={temp:.4f}, LogitAdjust_tau={tau:.3f}, fusion_alpha={alpha:.2f}")
    print(format_metrics_summary(f"{cfg.run_name} | VAL ", val_metrics))
    print(format_metrics_summary(f"{cfg.run_name} | TEST", test_metrics))
    print("=" * 88 + "\n")

    tokenizer.save_pretrained(run_dir / "tokenizer")
    np.savez_compressed(
        run_dir / "logits.npz",
        val_primary_logits=val_p_logits.astype(np.float32),
        val_multi_logits=val_m_logits.astype(np.float32),
        test_primary_logits=test_p_logits.astype(np.float32),
        test_multi_logits=test_m_logits.astype(np.float32),
    )

    summary = {
        "run_name": cfg.run_name,
        "backbone": cfg.backbone,
        "dataset_version": ds_fp["dataset_version"],
        "dataset_digest": ds_fp["dataset_digest"],
        "split_sizes": {
            "train": int(len(y_train_p)),
            "validation": int(len(y_val_p)),
            "test": int(len(y_test_p)),
        },
        "params_millions": round(total_params / 1e6, 2),
        "trainable_params_millions": round(trainable_params / 1e6, 2),
        "elapsed_minutes": round((time.time() - t0) / 60.0, 2),
        "misar_adapter_stats": misar.stats,
        "config": asdict(cfg),
        "postprocessing": postproc,
        "history": history,
        "validation": val_metrics,
        "test": test_metrics,
    }
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(REPORTS_DIR / f"metrics_{cfg.run_name}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary
