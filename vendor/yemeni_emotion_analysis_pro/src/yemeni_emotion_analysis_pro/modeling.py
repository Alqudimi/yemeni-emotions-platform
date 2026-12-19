"""SOTA v2.0 Unified Dual-Head + SupCon Architecture with LoRA / QLoRA & Causal LLM Support.

Supports:
- Bidirectional Arabic & Multilingual Encoders: MARBERTv2, SaudiBERT, AraBERTv02-Twitter-Large,
  mDeBERTa-v3, CAMeLBERT-DA, ARBERTv2, BGE-M3
- Causal Decoder LLMs (with 4-bit NF4 QLoRA or FP16 LoRA): Qwen2.5-3B-Instruct, Qwen3-1.7B, Qwen3-4B
- Weighted Layer Pooling across last K hidden layers
- Tri-Pooling: Anchor ([CLS] for encoders / Last non-pad token for Causal LLMs)
              ⊕ Masked Mean Pooling ⊕ Learned Masked Attention Pooling
- Projection + LayerNorm + GELU bottleneck
- 5-branch Multi-Sample Dropout (Inoue, 2019)
- Joint Primary (13-way) + Multi-Label (13-way) + L2-Normalized SupCon Projection (256-dim) Heads
- PEFT LoRA & 4-bit NF4 QLoRA with optional top-layer unfreezing
- Layer-wise Learning Rate Decay (LLRD) across BERT/RoBERTa/DeBERTa/Qwen

Author: Abdulaziz mohammed Alqudimi (Alqudimi)
Email: abodx1234freey@gmail.com
"""

from __future__ import annotations

import re
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

from .config import NUM_LABELS

CAUSAL_MODEL_TYPES = {"qwen2", "qwen3", "llama", "mistral", "gemma", "gemma2", "phi", "phi3", "falcon", "gpt2"}


def detect_lora_target_modules(encoder: nn.Module) -> list[str]:
    """Automatically detect optimal linear projection module names for PEFT LoRA."""
    linear_leaf_names: set[str] = set()
    for name, mod in encoder.named_modules():
        if isinstance(mod, nn.Linear) or "Linear4bit" in type(mod).__name__:
            leaf = name.split(".")[-1]
            linear_leaf_names.add(leaf)

    # Priority order: Qwen/LLaMA -> DeBERTa-v3 -> BERT/RoBERTa/Electra
    candidate_sets = [
        ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ["query_proj", "key_proj", "value_proj", "dense"],
        ["query", "key", "value", "dense"],
        ["q_lin", "k_lin", "v_lin", "out_lin"],
    ]
    for cset in candidate_sets:
        found = [m for m in cset if m in linear_leaf_names]
        if len(found) >= 2:
            return found
    return sorted(linear_leaf_names)


class WeightedLayerPooling(nn.Module):
    """Learnable softmax-weighted combination of the last K hidden layers."""

    def __init__(self, num_layers: int = 4) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.layer_weights = nn.Parameter(torch.zeros(num_layers))

    def forward(self, all_hidden_states: tuple[torch.Tensor, ...]) -> torch.Tensor:
        k = min(self.num_layers, len(all_hidden_states))
        selected = torch.stack(all_hidden_states[-k:], dim=0)  # [K, B, L, H]
        weights = torch.softmax(self.layer_weights[:k], dim=0).view(-1, 1, 1, 1)
        return (weights * selected).sum(dim=0)  # [B, L, H]


class MaskedAttentionPooling(nn.Module):
    """Learned token-level attention pooling over non-padding tokens."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        scores = self.attn(hidden_states).squeeze(-1)  # [B, L]
        scores = scores.masked_fill(attention_mask == 0, -1e4)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)  # [B, L, 1]
        return (hidden_states * weights).sum(dim=1)  # [B, H]


def _load_encoder_pretrained(backbone_name: str, load_kwargs: dict[str, Any], dtype: torch.dtype | None = None) -> nn.Module:
    """Load AutoModel with dtype compatible across transformers v4 (`torch_dtype`) and v5 (`dtype`)."""
    kwargs = dict(load_kwargs)
    if dtype is not None:
        try:
            return AutoModel.from_pretrained(backbone_name, dtype=dtype, **kwargs)
        except TypeError:
            return AutoModel.from_pretrained(backbone_name, torch_dtype=dtype, **kwargs)
    return AutoModel.from_pretrained(backbone_name, **kwargs)


def _enable_activation_checkpointing(encoder: nn.Module) -> None:
    """Enable activation/gradient checkpointing cleanly across transformers v4 and v5."""
    if hasattr(encoder, "activation_checkpointing_enable"):
        try:
            encoder.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
            return
        except TypeError:
            encoder.activation_checkpointing_enable()
            return
    if hasattr(encoder, "gradient_checkpointing_enable"):
        try:
            encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            encoder.gradient_checkpointing_enable()


class YemeniEmotionDualHeadModel(nn.Module):
    """Dual-head + SupCon Transformer/LLM for Yemeni Multi-Emotion Classification."""

    def __init__(
        self,
        backbone_name: str,
        num_labels: int = NUM_LABELS,
        num_pool_layers: int = 4,
        dropout_rates: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5),
        proj_dim: int = 256,
        gradient_checkpointing: bool = False,
        use_lora: bool = False,
        use_qlora: bool = False,
        lora_r: int = 32,
        lora_alpha: int = 64,
        lora_dropout: float = 0.05,
        unfreeze_top_layers: int = 0,
        device_index: int = 0,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.num_labels = num_labels
        self.num_pool_layers = num_pool_layers
        self.use_lora = use_lora or use_qlora
        self.use_qlora = use_qlora
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.unfreeze_top_layers = unfreeze_top_layers
        self.device_index = device_index

        self.config = AutoConfig.from_pretrained(backbone_name, trust_remote_code=True)
        self.config.output_hidden_states = True
        if hasattr(self.config, "use_cache"):
            self.config.use_cache = False

        self.is_causal = getattr(self.config, "model_type", "").lower() in CAUSAL_MODEL_TYPES

        load_kwargs: dict[str, Any] = {
            "config": self.config,
            "trust_remote_code": True,
        }
        desired_dtype: torch.dtype | None = None
        if use_qlora:
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            load_kwargs["device_map"] = {"": device_index}
        elif self.is_causal and self.use_lora:
            # Keep frozen base weights in FP16 to halve VRAM; trainable LoRA adapters are cast to FP32 below
            desired_dtype = torch.float16
        else:
            # Explicit FP32 master weights (prevents transformers v5 loading checkpoints like mDeBERTa-v3
            # in FP16, which would raise `ValueError: Attempting to unscale FP16 gradients` under AMP GradScaler)
            desired_dtype = torch.float32

        self.encoder = _load_encoder_pretrained(backbone_name, load_kwargs, dtype=desired_dtype)

        if gradient_checkpointing:
            _enable_activation_checkpointing(self.encoder)

        if self.use_lora:
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

            if use_qlora:
                self.encoder = prepare_model_for_kbit_training(
                    self.encoder, use_gradient_checkpointing=gradient_checkpointing
                )
            target_modules = detect_lora_target_modules(self.encoder)
            peft_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                bias="none",
                target_modules=target_modules,
            )
            self.encoder = get_peft_model(self.encoder, peft_cfg)

            # Required so activation checkpointing propagates gradients cleanly through frozen base + LoRA
            if gradient_checkpointing and not use_qlora and hasattr(self.encoder, "enable_input_require_grads"):
                self.encoder.enable_input_require_grads()

            # Optionally unfreeze the top K transformer blocks (for hybrid LoRA+TopFT on non-quantized encoders!)
            if unfreeze_top_layers > 0 and not use_qlora:
                num_layers = getattr(self.config, "num_hidden_layers", 12)
                min_layer = max(0, num_layers - unfreeze_top_layers)
                for name, param in self.encoder.named_parameters():
                    m = re.search(r"\.(?:layer|layers)\.(\d+)\.", name)
                    if m and int(m.group(1)) >= min_layer:
                        param.requires_grad = True

        # AMP GradScaler invariant: ALL trainable master parameters MUST be FP32 so unscale_() never sees FP16 grads
        for param in self.encoder.parameters():
            if param.requires_grad and param.is_floating_point() and param.dtype != torch.float32:
                param.data = param.data.float()

        hidden = self.config.hidden_size
        self.layer_pool = WeightedLayerPooling(num_layers=num_pool_layers)
        self.attn_pool = MaskedAttentionPooling(hidden)

        self.fusion = nn.Sequential(
            nn.LayerNorm(hidden * 3),
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )

        self.dropouts = nn.ModuleList([nn.Dropout(p) for p in dropout_rates])
        self.primary_head = nn.Linear(hidden, num_labels)
        self.multi_head = nn.Linear(hidden, num_labels)

        # Supervised Contrastive (SupCon) projection head
        self.proj_head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, proj_dim),
        )

        self._init_head_weights()

    def _init_head_weights(self) -> None:
        for mod in [self.attn_pool, self.fusion, self.primary_head, self.multi_head, self.proj_head]:
            for m in mod.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def get_embedding_module(self) -> nn.Module | None:
        """Locate the input word embedding module for FGM adversarial perturbations."""
        enc = self.encoder
        if hasattr(enc, "get_input_embeddings"):
            emb = enc.get_input_embeddings()
            if emb is not None:
                return emb
        for name, mod in enc.named_modules():
            if isinstance(mod, nn.Embedding) and ("word_embeddings" in name or "embed_tokens" in name):
                return mod
        return None

    def _uses_compact_adapter_checkpoint(self) -> bool:
        """Whether to save only trainable parameters + heads (all LoRA / QLoRA runs).

        Reduces BGE-M3 (587M) and AraBERT-Large (389M) LoRA+Top4 checkpoints from
        2.35 GB / 1.55 GB down to ~278 MB while remaining 100% backward-compatible
        when loading legacy full-weight LoRA checkpoints.
        """
        return self.use_qlora or self.use_lora

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Return compact state dict: full weights for standard FT, or trainable/LoRA + heads for LoRA/QLoRA."""
        if self._uses_compact_adapter_checkpoint():
            trainable_names = {n for n, p in self.named_parameters() if p.requires_grad}
            return {
                k: v.detach().cpu().contiguous()
                for k, v in self.state_dict().items()
                if v.is_floating_point() and (k in trainable_names or not k.startswith("encoder."))
            }
        return {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}

    def load_trainable_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        if self._uses_compact_adapter_checkpoint():
            # Backward-compatible: accept BOTH compact adapter checkpoints and legacy full-weight LoRA checkpoints
            if len(state) >= len(self.state_dict()):
                self.load_state_dict(state, strict=True)
                return
            incompatible = self.load_state_dict(state, strict=False)
            if incompatible.unexpected_keys:
                raise RuntimeError(f"Unexpected keys in checkpoint: {incompatible.unexpected_keys[:10]}")
            trainable_names = {n for n, p in self.named_parameters() if p.requires_grad}
            missing_trainable = [k for k in incompatible.missing_keys if k in trainable_names or not k.startswith("encoder.")]
            if missing_trainable:
                raise RuntimeError(f"Missing trainable/head keys in checkpoint: {missing_trainable[:10]}")
        else:
            self.load_state_dict(state, strict=True)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        seq = self.layer_pool(outputs.hidden_states).float()  # [B, L, H] in float32 for stable pooling

        if self.is_causal:
            # Last non-padding token representation for causal LLMs (right-padded batches)
            last_idx = attention_mask.sum(dim=1).clamp(min=1) - 1  # [B]
            anchor_vec = seq[torch.arange(seq.size(0), device=seq.device), last_idx, :]
        else:
            anchor_vec = seq[:, 0, :]

        mask_f = attention_mask.unsqueeze(-1).float()
        mean_vec = (seq * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-6)
        attn_vec = self.attn_pool(seq, attention_mask)

        fused = self.fusion(torch.cat([anchor_vec, mean_vec, attn_vec], dim=-1))

        # 5-branch Multi-Sample Dropout
        primary_logits = sum(self.primary_head(drop(fused)) for drop in self.dropouts) / len(self.dropouts)
        multi_logits = sum(self.multi_head(drop(fused)) for drop in self.dropouts) / len(self.dropouts)
        proj_emb = F.normalize(self.proj_head(fused), p=2, dim=-1)

        return {
            "primary_logits": primary_logits,
            "multi_logits": multi_logits,
            "proj_embeddings": proj_emb,
        }


def build_llrd_param_groups(
    model: YemeniEmotionDualHeadModel,
    encoder_lr: float = 2e-5,
    head_lr: float = 1e-4,
    weight_decay: float = 0.01,
    llrd_decay: float = 0.92,
) -> list[dict[str, Any]]:
    """Construct Layer-wise Learning Rate Decay (LLRD) parameter groups for BERT/DeBERTa/Qwen/LoRA."""
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "layer_norm.weight", "layer_norm.bias", "norm.weight")
    num_layers = getattr(model.config, "num_hidden_layers", 12)

    groups: dict[tuple[float, float], list[nn.Parameter]] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        wd = 0.0 if any(nd in name for nd in no_decay) else weight_decay

        if not name.startswith("encoder."):
            lr = head_lr
        elif "lora_" in name:
            # LoRA adapters use encoder_lr directly (typically 1e-4 to 2e-4)
            lr = encoder_lr
        elif "embeddings" in name or "embed_tokens" in name:
            lr = encoder_lr * (llrd_decay ** (num_layers + 1))
        else:
            m = re.search(r"\.(?:layer|layers)\.(\d+)\.", name)
            if m:
                layer_idx = int(m.group(1))
                lr = encoder_lr * (llrd_decay ** (num_layers - layer_idx))
            else:
                lr = encoder_lr

        key = (round(lr, 10), wd)
        groups.setdefault(key, []).append(param)

    return [
        {"params": params, "lr": lr, "weight_decay": wd}
        for (lr, wd), params in groups.items()
    ]
