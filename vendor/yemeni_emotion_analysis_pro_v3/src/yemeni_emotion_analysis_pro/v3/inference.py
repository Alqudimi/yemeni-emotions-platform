"""Production-ready Inference Engine (v3.1 `user6`) for 6-Class Yemeni Arabic Emotion Analysis.

Supports standalone or multi-backbone calibrated ensemble inference across Full-FT & LoRA+TopK models
with Data-v3 Misar Adaptive Preprocessing, Temperature Scaling, CV-validated per-class calibration,
Hierarchical 11-Class Noisy-OR Fusion, and exact 6-class taxonomy constraint decoding.

Author: Abdulaziz mohammed Alqudimi (Alqudimi)
Email: abodx1234freey@gmail.com
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file as safetensors_load
from scipy.special import expit
from transformers import AutoTokenizer

from ..trainer import tokenize_head_tail
from .config import (
    V3_ID2LABEL,
    V3_LABEL_ARABIC,
    V3_LABEL_COLS,
    V3_NUM_FINE_LABELS,
    V3_NUM_LABELS,
)
from .evaluation import decode_v3_multilabel_with_constraints
from .modeling import YemeniEmotionV3Model
from .postprocessing import (
    apply_v3_primary_postproc,
    apply_v3_temperature,
    fine_logits_to_coarse_probs,
    fuse_v3_multi_probs,
)
from .preprocessing import V3MisarTokenizerAdapter


class YemeniEmotionV3Predictor:
    """High-speed production predictor for single or multi-backbone YEME v3 (`user6`) models."""

    def __init__(
        self,
        model_dirs: list[Path],
        weights_primary: list[float] | None = None,
        per_class_primary_weights: list[list[float]] | None = None,
        weights_multi: list[float] | None = None,
        per_class_multi_weights: list[list[float]] | None = None,
        temperatures: list[float] | None = None,
        global_temperature: float = 1.0,
        logit_adjust_tau: float = 0.0,
        class_bias: list[float] | None = None,
        class_log_priors: list[float] | None = None,
        fusion_alpha: float = 0.15,
        fine_fusion_alpha: float = 0.0,
        thresholds: list[float] | None = None,
        max_length: int = 192,
        head_tokens: int = 128,
        device: str | None = None,
        lazy_load: bool | None = None,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.max_length = max_length
        self.head_tokens = head_tokens
        self.global_temperature = global_temperature
        self.logit_adjust_tau = logit_adjust_tau
        self.class_bias = np.array(class_bias, dtype=np.float64) if class_bias is not None else None
        self.class_log_priors = (
            np.array(class_log_priors, dtype=np.float64) if class_log_priors is not None else None
        )
        self.fusion_alpha = fusion_alpha
        self.fine_fusion_alpha = fine_fusion_alpha
        self.thresholds = np.array(
            thresholds if thresholds is not None else [0.5] * V3_NUM_LABELS, dtype=np.float32
        )

        self.model_dirs = [Path(d) for d in model_dirs]
        n = len(self.model_dirs)
        self.weights_primary = np.array(
            weights_primary if weights_primary is not None else [1.0 / n] * n, dtype=np.float64
        )
        self.per_class_primary_weights = (
            np.array(per_class_primary_weights, dtype=np.float64)
            if per_class_primary_weights is not None
            else None
        )
        self.weights_multi = np.array(
            weights_multi if weights_multi is not None else [1.0 / n] * n, dtype=np.float64
        )
        self.per_class_multi_weights = (
            np.array(per_class_multi_weights, dtype=np.float64)
            if per_class_multi_weights is not None
            else None
        )
        self.temperatures = temperatures if temperatures is not None else [1.0] * n
        self.lazy_load = (n >= 3 and self.device.type == "cuda") if lazy_load is None else lazy_load

        self.models: list[YemeniEmotionV3Model | None] = []
        self.tokenizers: list[Any] = []
        self.adapters: list[V3MisarTokenizerAdapter] = []
        self.model_metas: list[dict[str, Any]] = []

        for mdir in self.model_dirs:
            with open(mdir / "metrics.json", "r", encoding="utf-8") as f:
                meta = json.load(f)
            backbone = meta["backbone"]
            tok_dir = mdir / "tokenizer"
            tok = AutoTokenizer.from_pretrained(tok_dir if tok_dir.exists() else backbone, trust_remote_code=True)
            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token
            self.model_metas.append(meta)
            self.tokenizers.append(tok)
            self.adapters.append(V3MisarTokenizerAdapter(tok))
            if self.lazy_load:
                self.models.append(None)
            else:
                self.models.append(self._load_single_model(mdir, meta))

    def _load_single_model(self, mdir: Path, meta: dict[str, Any]) -> YemeniEmotionV3Model:
        backbone = meta["backbone"]
        mcfg = meta.get("config", {})
        model = YemeniEmotionV3Model(
            backbone_name=backbone,
            num_labels=V3_NUM_LABELS,
            num_fine_labels=V3_NUM_FINE_LABELS,
            use_lora=bool(mcfg.get("use_lora", False)),
            lora_r=int(mcfg.get("lora_r", 32)),
            lora_alpha=int(mcfg.get("lora_alpha", 64)),
            lora_dropout=float(mcfg.get("lora_dropout", 0.05)),
            unfreeze_top_layers=int(mcfg.get("unfreeze_top_layers", 0)),
            device_index=int(self.device.index or 0) if self.device.type == "cuda" else 0,
        )
        state = safetensors_load(str(mdir / "model.safetensors"))
        model.load_trainable_state_dict(state)
        model.to(self.device)
        model.eval()
        return model

    @classmethod
    def from_ensemble_config(cls, config_path: Path, models_root: Path) -> "YemeniEmotionV3Predictor":
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        model_dirs = [models_root / name for name in cfg["transformer_models"]]
        pp = cfg["postprocessing"]
        use_pc_p = bool(cfg.get("use_per_class_primary", False))
        use_pc_m = bool(cfg.get("use_per_class_multi", False))
        return cls(
            model_dirs=model_dirs,
            weights_primary=cfg["primary_weights"],
            per_class_primary_weights=cfg.get("per_class_primary_weights") if use_pc_p else None,
            weights_multi=cfg["multi_weights"],
            per_class_multi_weights=cfg.get("per_class_multi_weights") if use_pc_m else None,
            temperatures=cfg["individual_temperatures"],
            global_temperature=pp["temperature"],
            logit_adjust_tau=pp.get("logit_adjust_tau", 0.0),
            class_bias=pp.get("class_bias"),
            class_log_priors=pp.get("class_log_priors"),
            fusion_alpha=pp["fusion_alpha"],
            fine_fusion_alpha=pp.get("fine_fusion_alpha", 0.0),
            thresholds=pp["thresholds"],
        )

    @classmethod
    def from_checkpoint(cls, model_dir: Path, device: str | None = None) -> "YemeniEmotionV3Predictor":
        meta = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
        pp = meta["postprocessing"]
        return cls(
            model_dirs=[model_dir],
            global_temperature=pp["temperature"],
            logit_adjust_tau=pp.get("logit_adjust_tau", 0.0),
            class_bias=pp.get("class_bias"),
            class_log_priors=pp.get("class_log_priors"),
            fusion_alpha=pp["fusion_alpha"],
            fine_fusion_alpha=pp.get("fine_fusion_alpha", 0.0),
            thresholds=pp["thresholds"],
            device=device,
        )

    @torch.no_grad()
    def predict(self, texts: str | list[str], batch_size: int = 64) -> list[dict[str, Any]]:
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return []

        blended_p = np.zeros((len(texts), V3_NUM_LABELS), dtype=np.float64)
        blended_m = np.zeros((len(texts), V3_NUM_LABELS), dtype=np.float64)
        blended_f = np.zeros((len(texts), V3_NUM_FINE_LABELS), dtype=np.float64)

        for idx, (mdir, meta, cached_model, tok, adapter, wp, wm, temp) in enumerate(
            zip(
                self.model_dirs,
                self.model_metas,
                self.models,
                self.tokenizers,
                self.adapters,
                self.weights_primary,
                self.weights_multi,
                self.temperatures,
            )
        ):
            model = cached_model if cached_model is not None else self._load_single_model(mdir, meta)
            mcfg = meta.get("config", {})
            eff_max_len = min(self.max_length, int(mcfg.get("max_length", self.max_length)))
            eff_head_tok = min(self.head_tokens, int(mcfg.get("head_tokens", self.head_tokens)), eff_max_len)
            eff_bsz = min(batch_size, int(mcfg.get("eval_batch_size", batch_size)))
            pad_id = int(tok.pad_token_id)

            cleaned = adapter.clean_batch(texts)
            encoded_ids = tokenize_head_tail(cleaned, tok, max_length=eff_max_len, head_tokens=eff_head_tok)
            p_chunks, m_chunks, f_chunks = [], [], []
            for start in range(0, len(encoded_ids), eff_bsz):
                batch_ids = encoded_ids[start : start + eff_bsz]
                max_l = ((max(len(x) for x in batch_ids) + 7) // 8) * 8
                bsz_cur = len(batch_ids)
                input_ids = torch.full((bsz_cur, max_l), pad_id, dtype=torch.long, device=self.device)
                attention_mask = torch.zeros((bsz_cur, max_l), dtype=torch.long, device=self.device)
                for bi, seq in enumerate(batch_ids):
                    seq_l = len(seq)
                    input_ids[bi, :seq_l] = torch.tensor(seq, dtype=torch.long, device=self.device)
                    attention_mask[bi, :seq_l] = 1
                with torch.amp.autocast(
                    self.device.type,
                    dtype=torch.float16,
                    enabled=(self.device.type == "cuda"),
                ):
                    out = model(input_ids=input_ids, attention_mask=attention_mask)
                p_chunks.append(out["primary_logits"].float().cpu().numpy())
                m_chunks.append(out["multi_logits"].float().cpu().numpy())
                f_chunks.append(out["fine_logits"].float().cpu().numpy())

            if cached_model is None:
                del model
                gc.collect()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

            p_lg = np.concatenate(p_chunks, axis=0) / temp
            m_lg = np.concatenate(m_chunks, axis=0)
            f_lg = np.concatenate(f_chunks, axis=0)
            if self.per_class_primary_weights is not None:
                blended_p += p_lg * self.per_class_primary_weights[:, idx][None, :]
            else:
                blended_p += wp * p_lg
            if self.per_class_multi_weights is not None:
                blended_m += m_lg * self.per_class_multi_weights[:, idx][None, :]
            else:
                blended_m += wm * m_lg
            blended_f += wm * f_lg

        cal_prim_probs = apply_v3_temperature(blended_p, self.global_temperature)
        adj_prim_probs = apply_v3_primary_postproc(
            blended_p,
            self.global_temperature,
            self.logit_adjust_tau,
            self.class_log_priors,
            class_bias=self.class_bias,
        )
        fine_coarse = fine_logits_to_coarse_probs(blended_f) if self.fine_fusion_alpha > 0.0 else None
        multi_probs = fuse_v3_multi_probs(
            cal_prim_probs,
            expit(blended_m),
            alpha_prim=self.fusion_alpha,
            fine_coarse_probs=fine_coarse,
            alpha_fine=self.fine_fusion_alpha,
        )
        prim_preds, multi_preds = decode_v3_multilabel_with_constraints(
            adj_prim_probs, multi_probs, self.thresholds, enforce_primary_in_multi=True
        )

        results: list[dict[str, Any]] = []
        for i, orig in enumerate(texts):
            p_id = int(prim_preds[i])
            p_label = V3_ID2LABEL[p_id]
            active_ids = [c for c in range(V3_NUM_LABELS) if multi_preds[i, c] == 1]
            active_ids.sort(key=lambda c: (0 if c == p_id else 1, -multi_probs[i, c]))
            active_labels = [V3_ID2LABEL[c] for c in active_ids]

            results.append(
                {
                    "text": orig,
                    "primary_emotion": p_label,
                    "primary_emotion_ar": V3_LABEL_ARABIC[p_label],
                    "primary_confidence": round(float(adj_prim_probs[i, p_id]), 4),
                    "merged_label": "|".join(active_labels),
                    "active_emotions": active_labels,
                    "active_emotions_ar": [V3_LABEL_ARABIC[c] for c in active_labels],
                    "primary_probabilities": {
                        V3_LABEL_COLS[c]: round(float(adj_prim_probs[i, c]), 4) for c in range(V3_NUM_LABELS)
                    },
                    "multilabel_probabilities": {
                        V3_LABEL_COLS[c]: round(float(multi_probs[i, c]), 4) for c in range(V3_NUM_LABELS)
                    },
                }
            )
        return results
