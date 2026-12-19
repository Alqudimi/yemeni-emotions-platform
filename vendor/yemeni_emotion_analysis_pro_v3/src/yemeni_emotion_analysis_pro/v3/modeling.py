"""SOTA v3 Hierarchical Triple-Head + SupCon Transformer Architecture for YEME v3 (`user6` 6-class).

Upgrades over v2 for data_v3:
- Weighted Layer Pooling across last K hidden layers
- Tri-Pooling: Anchor ([CLS] / Last non-pad token) ⊕ Masked Mean ⊕ Learned Masked Attention Pooling
- LayerNorm + Linear + GELU + LayerNorm fusion bottleneck
- 5-branch Multi-Sample Dropout (Inoue, 2019)
- Four coordinated heads:
  1. `primary_head`: 6-way primary stance/emotion logits
  2. `multi_head`: 6-way multi-label logits
  3. `fine_head`: 11-way auxiliary hierarchical fine-grained sub-emotion logits
     (prevents semantic collapse inside POSITIVE's 5 sub-emotions & AFFECTION's 2 sub-emotions!)
  4. `proj_head`: 256-dim L2-normalized SupCon projection head
- Full support for Full-FT, PEFT LoRA, LoRA + Top-K Unfrozen (compact adapter+head safetensors!),
  LLRD, and FP32 master weights invariant for rock-solid FP16 AMP on Tesla T4.

Author: Abdulaziz mohammed Alqudimi (Alqudimi)
Email: abodx1234freey@gmail.com
"""

from __future__ import annotations

import re
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig

from ..modeling import (
    CAUSAL_MODEL_TYPES,
    MaskedAttentionPooling,
    WeightedLayerPooling,
    _enable_activation_checkpointing,
    _load_encoder_pretrained,
    detect_lora_target_modules,
)
from .config import V3_NUM_FINE_LABELS, V3_NUM_LABELS


class YemeniEmotionV3Model(nn.Module):
    """Hierarchical Triple-Head + SupCon Transformer for YEME v3 (`user6` 6-class)."""

    def __init__(
        self,
        backbone_name: str,
        num_labels: int = V3_NUM_LABELS,
        num_fine_labels: int = V3_NUM_FINE_LABELS,
        num_pool_layers: int = 4,
        dropout_rates: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5),
        proj_dim: int = 256,
        gradient_checkpointing: bool = False,
        use_lora: bool = False,
        lora_r: int = 32,
        lora_alpha: int = 64,
        lora_dropout: float = 0.05,
        unfreeze_top_layers: int = 0,
        device_index: int = 0,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.num_labels = num_labels
        self.num_fine_labels = num_fine_labels
        self.num_pool_layers = num_pool_layers
        self.use_lora = use_lora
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
        desired_dtype = torch.float16 if (self.is_causal and self.use_lora) else torch.float32
        self.encoder = _load_encoder_pretrained(backbone_name, load_kwargs, dtype=desired_dtype)

        if gradient_checkpointing:
            _enable_activation_checkpointing(self.encoder)

        if self.use_lora:
            from peft import LoraConfig, get_peft_model

            target_modules = detect_lora_target_modules(self.encoder)
            peft_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                bias="none",
                target_modules=target_modules,
            )
            self.encoder = get_peft_model(self.encoder, peft_cfg)

            if gradient_checkpointing and hasattr(self.encoder, "enable_input_require_grads"):
                self.encoder.enable_input_require_grads()

            if unfreeze_top_layers > 0:
                num_layers = getattr(self.config, "num_hidden_layers", 12)
                min_layer = max(0, num_layers - unfreeze_top_layers)
                for name, param in self.encoder.named_parameters():
                    m = re.search(r"\.(?:layer|layers)\.(\d+)\.", name)
                    if m and int(m.group(1)) >= min_layer:
                        param.requires_grad = True

        # FP32 master weights invariant for GradScaler stability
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
        self.fine_head = nn.Linear(hidden, num_fine_labels)
        self.proj_head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, proj_dim),
        )

        self._init_head_weights()

    def _init_head_weights(self) -> None:
        for mod in [self.attn_pool, self.fusion, self.primary_head, self.multi_head, self.fine_head, self.proj_head]:
            for m in mod.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def get_embedding_module(self) -> nn.Module | None:
        enc = self.encoder
        if hasattr(enc, "get_input_embeddings"):
            emb = enc.get_input_embeddings()
            if emb is not None:
                return emb
        for name, mod in enc.named_modules():
            if isinstance(mod, nn.Embedding) and ("word_embeddings" in name or "embed_tokens" in name):
                return mod
        return None

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Compact checkpointing: trainable LoRA+TopK+heads (~278MB) for LoRA runs, full weights for Full-FT."""
        if self.use_lora:
            trainable_names = {n for n, p in self.named_parameters() if p.requires_grad}
            return {
                k: v.detach().cpu().contiguous()
                for k, v in self.state_dict().items()
                if v.is_floating_point() and (k in trainable_names or not k.startswith("encoder."))
            }
        return {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}

    def load_trainable_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        if self.use_lora:
            if len(state) >= len(self.state_dict()):
                self.load_state_dict(state, strict=True)
                return
            incompatible = self.load_state_dict(state, strict=False)
            if incompatible.unexpected_keys:
                raise RuntimeError(f"Unexpected keys in v3 checkpoint: {incompatible.unexpected_keys[:10]}")
            trainable_names = {n for n, p in self.named_parameters() if p.requires_grad}
            missing = [k for k in incompatible.missing_keys if k in trainable_names or not k.startswith("encoder.")]
            if missing:
                raise RuntimeError(f"Missing trainable/head keys in v3 checkpoint: {missing[:10]}")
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
        seq = self.layer_pool(outputs.hidden_states).float()

        if self.is_causal:
            last_idx = attention_mask.sum(dim=1).clamp(min=1) - 1
            anchor_vec = seq[torch.arange(seq.size(0), device=seq.device), last_idx, :]
        else:
            anchor_vec = seq[:, 0, :]

        mask_f = attention_mask.unsqueeze(-1).float()
        mean_vec = (seq * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-6)
        attn_vec = self.attn_pool(seq, attention_mask)

        fused = self.fusion(torch.cat([anchor_vec, mean_vec, attn_vec], dim=-1))

        primary_logits = sum(self.primary_head(drop(fused)) for drop in self.dropouts) / len(self.dropouts)
        multi_logits = sum(self.multi_head(drop(fused)) for drop in self.dropouts) / len(self.dropouts)
        fine_logits = sum(self.fine_head(drop(fused)) for drop in self.dropouts) / len(self.dropouts)
        proj_emb = F.normalize(self.proj_head(fused), p=2, dim=-1)

        return {
            "primary_logits": primary_logits,
            "multi_logits": multi_logits,
            "fine_logits": fine_logits,
            "proj_embeddings": proj_emb,
        }


def build_v3_llrd_param_groups(
    model: YemeniEmotionV3Model,
    encoder_lr: float = 2.5e-5,
    head_lr: float = 1.5e-4,
    weight_decay: float = 0.01,
    llrd_decay: float = 0.92,
) -> list[dict[str, Any]]:
    """Construct Layer-wise Learning Rate Decay (LLRD) parameter groups."""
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

    return [{"params": params, "lr": lr, "weight_decay": wd} for (lr, wd), params in groups.items()]
