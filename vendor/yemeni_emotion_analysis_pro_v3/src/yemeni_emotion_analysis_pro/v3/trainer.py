"""SOTA v3 GPU Trainer for YEME `data_v3` (`user6` 6-class) with Enforced >= 6 Epochs Training.

Full v3 Training Stack:
- Data-v3 tailored Misar Tokenizer-Adaptive Preprocessing (Top-45 emoji coverage + TEL footer cleanup)
- Head+Tail truncation (first 128 + last 64 tokens; dynamic batching padded to multiple of 8 for T4 Tensor Cores)
- Hierarchical Triple-Head + SupCon Architecture (6-class Primary + 6-class Multi-Label + 11-class Fine-Grained Aux)
- Balanced 6-class Loss Suite: Flexible LS-CE / Mild-Focal + Hybrid BCE/ASL + Noisy-OR Hierarchy Consistency
  + Explicit NEUTRAL Mutual Exclusivity + SupCon + Optional R-Drop Symmetric KL
- Adversarial Regularization: FGM or AWP (starting smoothly mid-training)
- PEFT LoRA + Top-K Unfreezing with compact adapter+head safetensors checkpointing
- LLRD + Cosine Warmup + FP16 AMP + Gradient Clipping + EMA evaluated alongside RAW
- **Strict Minimum Epoch Enforcement**: `epochs >= 6` and `min_epochs >= 6` (early stopping NEVER triggers
  before `min_epochs` full epochs complete, while always checkpointing the best EMA/RAW validation state!)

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
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from ..trainer import AWP, FGM, LengthBucketBatchSampler, ModelEMA, set_seed, tokenize_head_tail
from .config import (
    MIN_EPOCHS_REQUIRED,
    V3_DATA_RAW_DIR,
    V3_LABEL_COLS,
    V3_MODELS_DIR,
    V3_NUM_FINE_LABELS,
    V3_NUM_LABELS,
    V3_REPORTS_DIR,
)
from .data_loader import extract_v3_targets, get_v3_dataset_fingerprint, load_v3_splits
from .evaluation import compute_v3_composite_score, evaluate_v3_predictions, format_v3_metrics_summary
from .losses import JointYemeniV3Loss, compute_v3_class_weights, compute_v3_rdrop_kl
from .modeling import YemeniEmotionV3Model, build_v3_llrd_param_groups
from .postprocessing import (
    apply_v3_primary_postproc,
    apply_v3_temperature,
    compute_v3_class_log_priors,
    fine_logits_to_coarse_probs,
    fuse_v3_multi_probs,
    optimize_v3_postprocessing,
)
from .preprocessing import V3MisarTokenizerAdapter


@dataclass
class V3TrainConfig:
    backbone: str
    run_name: str
    max_length: int = 192
    head_tokens: int = 128
    epochs: int = 7
    min_epochs: int = MIN_EPOCHS_REQUIRED
    batch_size: int = 64
    eval_batch_size: int = 128
    grad_accum: int = 1
    encoder_lr: float = 2.8e-5
    head_lr: float = 1.5e-4
    weight_decay: float = 0.015
    llrd_decay: float = 0.92
    warmup_ratio: float = 0.08
    # Balanced 6-class + Hierarchical 11-class loss tuning
    focal_gamma: float = 0.75
    label_smoothing: float = 0.05
    multilabel_weight: float = 1.4
    asl_ratio: float = 0.35
    consistency_weight: float = 0.25
    exclusivity_weight: float = 0.15
    aux_fine_weight: float = 0.35
    hier_cons_weight: float = 0.10
    supcon_weight: float = 0.14
    supcon_temperature: float = 0.07
    cb_power: float = 0.15
    cb_max_ratio: float = 1.25
    # Mild stochastic token dropout during epochs for generalization across 6-7 epochs
    token_drop_prob: float = 0.03
    # Optional R-Drop symmetric KL regularization
    rdrop_weight: float = 0.0
    rdrop_prob: float = 0.35
    # Adversarial training (none | fgm | awp)
    adv_mode: str = "awp"
    adv_eps: float = 1e-2
    adv_lr: float = 1e-4
    adv_start_epoch: int = 3
    adv_prob: float = 0.40
    # PEFT LoRA + Top-K Unfreezing
    use_lora: bool = False
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    unfreeze_top_layers: int = 0
    # EMA, Eval cadence & Early Stopping (only active AFTER min_epochs!)
    ema_decay: float = 0.9992
    gradient_checkpointing: bool = False
    evals_per_epoch: int = 2
    early_stop_patience: int = 4
    seed: int = 42
    num_workers: int = 2
    # Testing-only override (NEVER used in production/Kaggle notebook)
    allow_short_smoke_test: bool = False
    max_train_samples: int = 0
    max_eval_samples: int = 0


class V3PreTokenizedDataset(Dataset):
    def __init__(
        self,
        input_ids_list: list[list[int]],
        primary_labels: np.ndarray,
        multi_labels: np.ndarray,
        fine_labels: np.ndarray | None = None,
        mask_token_id: int | None = None,
        token_drop_prob: float = 0.0,
    ) -> None:
        self.input_ids_list = input_ids_list
        self.primary_labels = primary_labels
        self.multi_labels = multi_labels
        self.fine_labels = fine_labels
        self.mask_token_id = mask_token_id
        self.token_drop_prob = token_drop_prob
        self.lengths = np.array([len(x) for x in input_ids_list], dtype=np.int32)

    def __len__(self) -> int:
        return len(self.input_ids_list)

    def __getitem__(self, idx: int):
        seq = self.input_ids_list[idx]
        if self.token_drop_prob > 0.0 and len(seq) > 6:
            new_seq = [seq[0]]
            for tok in seq[1:-1]:
                if random.random() < self.token_drop_prob:
                    if self.mask_token_id is not None:
                        new_seq.append(self.mask_token_id)
                else:
                    new_seq.append(tok)
            new_seq.append(seq[-1])
            seq = new_seq
        fine_row = (
            self.fine_labels[idx]
            if self.fine_labels is not None
            else np.zeros(V3_NUM_FINE_LABELS, dtype=np.float32)
        )
        return (seq, int(self.primary_labels[idx]), self.multi_labels[idx], fine_row)


def make_v3_collate_fn(pad_token_id: int):
    def collate(batch) -> dict[str, torch.Tensor]:
        ids_list, prims, multis, fines = zip(*batch)
        max_len = ((max(len(x) for x in ids_list) + 7) // 8) * 8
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
            "fine_labels": torch.tensor(np.stack(fines), dtype=torch.float32),
        }

    return collate


@torch.no_grad()
def predict_v3_logits(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    prim_chunks: list[np.ndarray] = []
    mult_chunks: list[np.ndarray] = []
    fine_chunks: list[np.ndarray] = []
    use_amp = device.type == "cuda"
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(input_ids=input_ids, attention_mask=attention_mask)
        prim_chunks.append(out["primary_logits"].float().cpu().numpy())
        mult_chunks.append(out["multi_logits"].float().cpu().numpy())
        fine_chunks.append(out["fine_logits"].float().cpu().numpy())
    return (
        np.concatenate(prim_chunks, axis=0),
        np.concatenate(mult_chunks, axis=0),
        np.concatenate(fine_chunks, axis=0),
    )


def train_v3_model(cfg: V3TrainConfig, raw_dir: Path = V3_DATA_RAW_DIR) -> dict[str, Any]:
    if not cfg.allow_short_smoke_test:
        if cfg.epochs < MIN_EPOCHS_REQUIRED:
            raise ValueError(
                f"v3 training requires epochs >= {MIN_EPOCHS_REQUIRED} (got epochs={cfg.epochs})!"
            )
        if cfg.min_epochs < MIN_EPOCHS_REQUIRED:
            cfg.min_epochs = MIN_EPOCHS_REQUIRED

    t0 = time.time()
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = V3_MODELS_DIR / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    V3_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*92}")
    print(
        f"Training SOTA v3 (user6) Model | run={cfg.run_name} | backbone={cfg.backbone}\n"
        f"  Epochs={cfg.epochs} (min_epochs={cfg.min_epochs}) | LoRA={cfg.use_lora}(top={cfg.unfreeze_top_layers}) "
        f"| Focal(g={cfg.focal_gamma}, ls={cfg.label_smoothing}) | AuxFine11={cfg.aux_fine_weight} "
        f"| SupCon={cfg.supcon_weight} | Adv={cfg.adv_mode}(start=ep{cfg.adv_start_epoch}) | RDrop={cfg.rdrop_weight}"
    )
    print(f"{'='*92}")

    ds_fp = get_v3_dataset_fingerprint(raw_dir)
    splits = load_v3_splits(raw_dir)
    if cfg.max_train_samples > 0:
        splits["train"] = splits["train"].iloc[: cfg.max_train_samples].reset_index(drop=True)
    if cfg.max_eval_samples > 0:
        splits["validation"] = splits["validation"].iloc[: cfg.max_eval_samples].reset_index(drop=True)
        splits["test"] = splits["test"].iloc[: cfg.max_eval_samples].reset_index(drop=True)

    y_train_p, y_train_m, y_train_f = extract_v3_targets(splits["train"])
    y_val_p, y_val_m, y_val_f = extract_v3_targets(splits["validation"])
    y_test_p, y_test_m, y_test_f = extract_v3_targets(splits["test"])
    train_log_priors = compute_v3_class_log_priors(y_train_p)

    tokenizer = AutoTokenizer.from_pretrained(cfg.backbone, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    misar = V3MisarTokenizerAdapter(tokenizer)
    print(
        f"V3 Misar Tokenizer Adapter: native_kept={misar.stats['native_kept']}, "
        f"mapped_emoji={misar.stats['mapped_to_emoji']}, mapped_arabic={misar.stats['mapped_to_arabic']}"
    )

    t_tok = time.time()
    tr_texts = misar.clean_batch(splits["train"]["original_text"].tolist())
    va_texts = misar.clean_batch(splits["validation"]["original_text"].tolist())
    te_texts = misar.clean_batch(splits["test"]["original_text"].tolist())

    tr_ids = tokenize_head_tail(tr_texts, tokenizer, cfg.max_length, cfg.head_tokens)
    va_ids = tokenize_head_tail(va_texts, tokenizer, cfg.max_length, cfg.head_tokens)
    te_ids = tokenize_head_tail(te_texts, tokenizer, cfg.max_length, cfg.head_tokens)
    print(
        f"Pre-tokenized {len(tr_ids):,} train / {len(va_ids):,} val / {len(te_ids):,} test in {time.time() - t_tok:.1f}s | "
        f"train mean_len={np.mean([len(x) for x in tr_ids]):.1f}, p95={np.percentile([len(x) for x in tr_ids], 95):.0f}"
    )

    train_ds = V3PreTokenizedDataset(
        tr_ids,
        y_train_p,
        y_train_m,
        fine_labels=y_train_f,
        mask_token_id=tokenizer.mask_token_id,
        token_drop_prob=cfg.token_drop_prob,
    )
    val_ds = V3PreTokenizedDataset(va_ids, y_val_p, y_val_m, fine_labels=y_val_f)
    test_ds = V3PreTokenizedDataset(te_ids, y_test_p, y_test_m, fine_labels=y_test_f)

    val_order = np.argsort(val_ds.lengths)
    val_inv_order = np.argsort(val_order)
    test_order = np.argsort(test_ds.lengths)
    test_inv_order = np.argsort(test_order)

    val_sorted_ds = V3PreTokenizedDataset(
        [va_ids[i] for i in val_order],
        y_val_p[val_order],
        y_val_m[val_order],
        fine_labels=y_val_f[val_order] if y_val_f is not None else None,
    )
    test_sorted_ds = V3PreTokenizedDataset(
        [te_ids[i] for i in test_order],
        y_test_p[test_order],
        y_test_m[test_order],
        fine_labels=y_test_f[test_order] if y_test_f is not None else None,
    )

    collate_fn = make_v3_collate_fn(pad_id)
    batch_sampler = LengthBucketBatchSampler(train_ds.lengths, batch_size=cfg.batch_size, seed=cfg.seed)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=batch_sampler,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_sorted_ds,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_sorted_ds,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn,
    )

    model = YemeniEmotionV3Model(
        backbone_name=cfg.backbone,
        num_labels=V3_NUM_LABELS,
        num_fine_labels=V3_NUM_FINE_LABELS,
        gradient_checkpointing=cfg.gradient_checkpointing,
        use_lora=cfg.use_lora,
        lora_r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        unfreeze_top_layers=cfg.unfreeze_top_layers,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"Model loaded: {total_params / 1e6:.2f}M total | {trainable_params / 1e6:.2f}M trainable "
        f"({100.0 * trainable_params / total_params:.1f}%)"
    )

    prim_counts = np.bincount(y_train_p, minlength=V3_NUM_LABELS)
    cb_w = compute_v3_class_weights(prim_counts, power=cfg.cb_power, max_ratio=cfg.cb_max_ratio)
    primary_class_weight = torch.tensor(cb_w, dtype=torch.float32, device=device)

    pos_counts = y_train_m.sum(axis=0)
    raw_ratio = np.clip((len(y_train_m) - pos_counts) / np.maximum(pos_counts, 1.0), 1.0, 20.0)
    pos_weight = torch.tensor(np.clip(np.power(raw_ratio, 0.25), 1.0, 2.2), dtype=torch.float32, device=device)

    fine_pos_weight = None
    if y_train_f is not None:
        f_pos = y_train_f.sum(axis=0)
        f_ratio = np.clip((len(y_train_f) - f_pos) / np.maximum(f_pos, 1.0), 1.0, 100.0)
        fine_pos_weight = torch.tensor(np.clip(np.power(f_ratio, 0.28), 1.0, 4.0), dtype=torch.float32, device=device)

    criterion = JointYemeniV3Loss(
        focal_gamma=cfg.focal_gamma,
        label_smoothing=cfg.label_smoothing,
        multilabel_weight=cfg.multilabel_weight,
        asl_ratio=cfg.asl_ratio,
        consistency_weight=cfg.consistency_weight,
        exclusivity_weight=cfg.exclusivity_weight,
        aux_fine_weight=cfg.aux_fine_weight if y_train_f is not None else 0.0,
        hier_cons_weight=cfg.hier_cons_weight if y_train_f is not None else 0.0,
        supcon_weight=cfg.supcon_weight,
        supcon_temperature=cfg.supcon_temperature,
        pos_weight=pos_weight,
        fine_pos_weight=fine_pos_weight,
        primary_class_weight=primary_class_weight,
    )

    param_groups = build_v3_llrd_param_groups(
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
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", init_scale=2**14, enabled=use_amp)
    ema = ModelEMA(model, decay=cfg.ema_decay)

    adv_helper: FGM | AWP | None = None
    if cfg.adv_mode == "fgm":
        adv_helper = FGM(model, epsilon=cfg.adv_eps)
    elif cfg.adv_mode == "awp":
        adv_helper = AWP(model, adv_lr=cfg.adv_lr, adv_eps=cfg.adv_eps)

    best_score = -1.0
    no_improve_evals = 0
    stop_early = False
    epochs_completed = 0
    best_ckpt_path = run_dir / "model.safetensors"
    history: list[dict[str, Any]] = []
    eval_interval_batches = max(1, len(train_loader) // max(1, cfg.evals_per_epoch))

    def _run_val(tag: str, cur_epoch: int, is_epoch_end: bool) -> bool:
        nonlocal best_score, no_improve_evals
        raw_vp, raw_vm, _ = predict_v3_logits(model, val_loader, device)
        raw_vp, raw_vm = raw_vp[val_inv_order], raw_vm[val_inv_order]
        raw_m = evaluate_v3_predictions(y_val_p, y_val_m, apply_v3_temperature(raw_vp, 1.0), expit(raw_vm))
        raw_score = compute_v3_composite_score(raw_m)

        ema.apply_shadow(model)
        ema_vp, ema_vm, _ = predict_v3_logits(model, val_loader, device)
        ema_vp, ema_vm = ema_vp[val_inv_order], ema_vm[val_inv_order]
        ema_m = evaluate_v3_predictions(y_val_p, y_val_m, apply_v3_temperature(ema_vp, 1.0), expit(ema_vm))
        ema_score = compute_v3_composite_score(ema_m)

        chosen_is_ema = ema_score >= raw_score
        chosen_score = ema_score if chosen_is_ema else raw_score
        chosen_m = ema_m if chosen_is_ema else raw_m

        print(
            f"  [VAL {tag}] {'EMA' if chosen_is_ema else 'RAW'} | "
            f"Comp={chosen_score*100:.2f} | "
            f"PrimAcc={chosen_m['primary']['accuracy']*100:.2f}% | "
            f"PrimMacF1={chosen_m['primary']['macro_f1']*100:.2f}% | "
            f"ML-MicF1={chosen_m['multilabel']['micro_f1']*100:.2f}% | "
            f"ML-MacF1={chosen_m['multilabel']['macro_f1']*100:.2f}% | "
            f"POS={chosen_m['per_class']['POSITIVE']['primary_f1']*100:.1f}% "
            f"SAD={chosen_m['per_class']['SADNESS']['primary_f1']*100:.1f}%"
        )

        if chosen_score > best_score + 1e-5:
            best_score = chosen_score
            no_improve_evals = 0
            if not chosen_is_ema:
                ema.restore(model)
            safetensors_save(model.trainable_state_dict(), str(best_ckpt_path))
            print(f"  >>> New BEST v3 checkpoint saved ({'EMA' if chosen_is_ema else 'RAW'}): comp={best_score*100:.3f}")
            if chosen_is_ema:
                ema.restore(model)
        else:
            ema.restore(model)
            # NEVER trigger early stopping before completing `min_epochs` full epochs!
            if cur_epoch > cfg.min_epochs or (cur_epoch == cfg.min_epochs and is_epoch_end):
                no_improve_evals += 1
                print(f"  [EarlyStop] Post-min-epochs no improvement ({no_improve_evals}/{cfg.early_stop_patience})")
            else:
                print(f"  [MinEpochGuard] Epoch {cur_epoch}/{cfg.min_epochs} — continuing full training (best={best_score*100:.2f})")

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
        can_stop = cur_epoch >= cfg.min_epochs and (cur_epoch > cfg.min_epochs or is_epoch_end)
        return can_stop and (no_improve_evals >= cfg.early_stop_patience)

    for epoch in range(1, cfg.epochs + 1):
        if stop_early:
            break
        batch_sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        ep_t0 = time.time()
        running_loss = 0.0
        running_fine = 0.0
        running_steps = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            p_tgt = batch["primary_labels"].to(device, non_blocking=True)
            m_tgt = batch["multi_labels"].to(device, non_blocking=True)
            f_tgt = batch["fine_labels"].to(device, non_blocking=True) if y_train_f is not None else None

            do_rdrop = cfg.rdrop_weight > 0.0 and epoch >= 2 and (random.random() < cfg.rdrop_prob)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                losses = criterion(
                    out["primary_logits"],
                    out["multi_logits"],
                    p_tgt,
                    m_tgt,
                    fine_logits=out["fine_logits"],
                    fine_targets=f_tgt,
                    proj_embeddings=out["proj_embeddings"],
                )
                total_step_loss = losses["loss"]
                if do_rdrop:
                    out2 = model(input_ids=input_ids, attention_mask=attention_mask)
                    losses2 = criterion(
                        out2["primary_logits"],
                        out2["multi_logits"],
                        p_tgt,
                        m_tgt,
                        fine_logits=out2["fine_logits"],
                        fine_targets=f_tgt,
                        proj_embeddings=out2["proj_embeddings"],
                    )
                    kl_rd = compute_v3_rdrop_kl(
                        out["primary_logits"],
                        out2["primary_logits"],
                        out["multi_logits"],
                        out2["multi_logits"],
                    )
                    total_step_loss = 0.5 * (total_step_loss + losses2["loss"]) + cfg.rdrop_weight * kl_rd
                loss = total_step_loss / cfg.grad_accum

            scaler.scale(loss).backward()
            running_loss += float(total_step_loss.item())
            running_fine += float(losses["loss_fine"].item())
            running_steps += 1

            if (
                adv_helper is not None
                and not do_rdrop
                and epoch >= cfg.adv_start_epoch
                and (cfg.adv_prob >= 1.0 or random.random() < cfg.adv_prob)
            ):
                if adv_helper.attack():
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        out_adv = model(input_ids=input_ids, attention_mask=attention_mask)
                        losses_adv = criterion(
                            out_adv["primary_logits"],
                            out_adv["multi_logits"],
                            p_tgt,
                            m_tgt,
                            fine_logits=out_adv["fine_logits"],
                            fine_targets=f_tgt,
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
                old_scale = scaler.get_scale() if use_amp else 1.0
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if (not use_amp) or scaler.get_scale() >= old_scale:
                    scheduler.step()
                    ema.update(model)

            if step_idx % 400 == 0 or step_idx == len(train_loader):
                elapsed = time.time() - ep_t0
                sps = (step_idx * cfg.batch_size) / max(elapsed, 1e-6)
                lr_now = scheduler.get_last_lr()[-1]
                print(
                    f"Epoch {epoch}/{cfg.epochs} | Batch {step_idx:4d}/{len(train_loader)} | "
                    f"Loss={running_loss / max(running_steps, 1):.4f} (Fine11={running_fine / max(running_steps, 1):.3f}) | "
                    f"LR={lr_now:.2e} | {sps:.0f} samples/s | {elapsed:.0f}s"
                )

            if cfg.evals_per_epoch >= 2 and step_idx % eval_interval_batches == 0 and step_idx < len(train_loader):
                if _run_val(f"ep{epoch}.mid", cur_epoch=epoch, is_epoch_end=False):
                    print(f"  [EarlyStop] Triggered after ep{epoch}.mid!")
                    stop_early = True
                    break

        if not stop_early:
            epochs_completed = epoch
            if _run_val(f"ep{epoch}.end", cur_epoch=epoch, is_epoch_end=True):
                print(f"  [EarlyStop] Triggered after ep{epoch}.end!")
                stop_early = True

    print("\nLoading best v3 checkpoint for final calibration, hierarchical fusion, and held-out TEST evaluation...")
    best_state = safetensors_load(str(best_ckpt_path))
    model.load_trainable_state_dict(best_state)
    model.to(device)

    val_p_lg, val_m_lg, val_f_lg = predict_v3_logits(model, val_loader, device)
    val_p_lg = val_p_lg[val_inv_order]
    val_m_lg = val_m_lg[val_inv_order]
    val_f_lg = val_f_lg[val_inv_order]

    test_p_lg, test_m_lg, test_f_lg = predict_v3_logits(model, test_loader, device)
    test_p_lg = test_p_lg[test_inv_order]
    test_m_lg = test_m_lg[test_inv_order]
    test_f_lg = test_f_lg[test_inv_order]

    postproc = optimize_v3_postprocessing(
        val_p_lg,
        val_m_lg,
        y_val_p,
        y_val_m,
        class_log_priors=train_log_priors,
        val_fine_logits=val_f_lg if cfg.aux_fine_weight > 0.0 else None,
        tune_primary_shift=True,
    )
    th = np.array(postproc["thresholds"], dtype=np.float32)
    temp = float(postproc["temperature"])
    tau = float(postproc["logit_adjust_tau"])
    class_bias = postproc.get("class_bias")
    alpha_p = float(postproc["fusion_alpha"])
    alpha_f = float(postproc.get("fine_fusion_alpha", 0.0))

    val_cal_p = apply_v3_temperature(val_p_lg, temp)
    val_adj_p = apply_v3_primary_postproc(val_p_lg, temp, tau, train_log_priors, class_bias=class_bias)
    val_fc = fine_logits_to_coarse_probs(val_f_lg) if alpha_f > 0.0 else None
    val_m_probs = fuse_v3_multi_probs(val_cal_p, expit(val_m_lg), alpha_prim=alpha_p, fine_coarse_probs=val_fc, alpha_fine=alpha_f)
    val_metrics = evaluate_v3_predictions(y_val_p, y_val_m, val_adj_p, val_m_probs, thresholds=th)

    test_cal_p = apply_v3_temperature(test_p_lg, temp)
    test_adj_p = apply_v3_primary_postproc(test_p_lg, temp, tau, train_log_priors, class_bias=class_bias)
    test_fc = fine_logits_to_coarse_probs(test_f_lg) if alpha_f > 0.0 else None
    test_m_probs = fuse_v3_multi_probs(test_cal_p, expit(test_m_lg), alpha_prim=alpha_p, fine_coarse_probs=test_fc, alpha_fine=alpha_f)
    test_metrics = evaluate_v3_predictions(y_test_p, y_test_m, test_adj_p, test_m_probs, thresholds=th)

    print("\n" + "=" * 92)
    print(format_v3_metrics_summary(f"{cfg.run_name} | VAL ", val_metrics))
    print(format_v3_metrics_summary(f"{cfg.run_name} | TEST", test_metrics))
    print("=" * 92 + "\n")

    tokenizer.save_pretrained(run_dir / "tokenizer")
    np.savez_compressed(
        run_dir / "logits.npz",
        val_primary_logits=val_p_lg.astype(np.float32),
        val_multi_logits=val_m_lg.astype(np.float32),
        val_fine_logits=val_f_lg.astype(np.float32),
        test_primary_logits=test_p_lg.astype(np.float32),
        test_multi_logits=test_m_lg.astype(np.float32),
        test_fine_logits=test_f_lg.astype(np.float32),
    )

    summary = {
        "run_name": cfg.run_name,
        "backbone": cfg.backbone,
        "dataset_family": "v3_user6",
        "dataset_version": ds_fp["dataset_version"],
        "dataset_digest": ds_fp["dataset_digest"],
        "num_labels": V3_NUM_LABELS,
        "classes": list(V3_LABEL_COLS),
        "split_sizes": {
            "train": int(len(y_train_p)),
            "validation": int(len(y_val_p)),
            "test": int(len(y_test_p)),
        },
        "epochs_completed": int(epochs_completed),
        "params_millions": round(total_params / 1e6, 2),
        "trainable_params_millions": round(trainable_params / 1e6, 2),
        "elapsed_minutes": round((time.time() - t0) / 60.0, 2),
        "config": asdict(cfg),
        "postprocessing": postproc,
        "history": history,
        "validation": val_metrics,
        "test": test_metrics,
    }
    (run_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (V3_REPORTS_DIR / f"metrics_{cfg.run_name}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
