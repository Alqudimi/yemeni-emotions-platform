"""SOTA v3 Hierarchical Multi-Task Loss Suite Tailored Specifically for Balanced 6-Class `data_v3` (`user6`).

Combines:
1. Flexible Primary Loss: Label-Smoothed Cross-Entropy (`gamma=0.0`) OR Mild Focal+LS (`gamma=0.75-1.0`)
   with gentle effective-number balancing (capped at 1.25x for balanced 6-class data_v3).
2. Hybrid Multi-Label Loss: Dampened Weighted BCE + Mild Asymmetric Loss (`gamma_neg=1.5, clip=0.03`).
3. Auxiliary Hierarchical 11-Class Fine-Grained Supervision (`aux_fine_head`):
   - Supervises all 11 constituent sub-emotions (`admiration/gratitude/hope_optimism/joy/pride` -> `POSITIVE`,
     `desire_longing/love_affection` -> `AFFECTION`, etc.), preventing semantic collapse inside `POSITIVE`!
   - Probabilistic Noisy-OR Hierarchy Consistency aligning coarse multi-label probabilities with
     `1 - prod(1 - p_fine_sub)`.
4. Exact Structural Taxonomy Consistency:
   - Primary-in-multilabel dominance (`relu(p_prim - p_mult)^2`)
   - NEUTRAL primary/multi probability alignment (`V3_NEUTRAL_IDX = 1`)
   - Explicit NEUTRAL mutual-exclusivity penalty (`p_neutral * max(p_emotions)`)
5. Multi-Label Supervised Contrastive Loss (`SupCon`, using `V3_NEUTRAL_IDX = 1`).
6. Optional R-Drop Symmetric KL consistency (`compute_v3_rdrop_kl`).

All computations run strictly in FP32 for rock-solid numerical stability under T4 FP16 AMP.

Author: Abdulaziz mohammed Alqudimi (Alqudimi)
Email: abodx1234freey@gmail.com
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import V3_COARSE_TO_FINE_INDICES, V3_NEUTRAL_IDX, V3_NUM_LABELS


def compute_v3_class_weights(
    counts: np.ndarray,
    power: float = 0.15,
    max_ratio: float = 1.25,
) -> np.ndarray:
    """Gentle inverse-frequency damping for balanced 6-class data_v3 (never distorts calibration)."""
    counts_f = np.maximum(counts.astype(np.float64), 1.0)
    raw = counts_f.max() / counts_f
    w = np.clip(np.power(raw, power), 1.0, max_ratio)
    w = w / w.mean()
    return w.astype(np.float32)


class PrimaryFocalLabelSmoothingLoss(nn.Module):
    """Multi-class Label-Smoothed Cross-Entropy (gamma=0) or Mild Focal+LS (gamma>0), AMP-FP32 safe."""

    def __init__(
        self,
        gamma: float = 0.75,
        label_smoothing: float = 0.05,
        class_weight: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.register_buffer("class_weight", class_weight if class_weight is not None else None)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        num_classes = logits_f.size(-1)
        log_probs = F.log_softmax(logits_f, dim=-1)

        with torch.no_grad():
            smooth_targets = torch.full_like(log_probs, self.label_smoothing / max(num_classes - 1, 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)

        ce_per_sample = -(smooth_targets * log_probs).sum(dim=-1)
        if self.gamma > 0.0:
            probs = log_probs.exp()
            pt = probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1).clamp(1e-6, 1.0)
            loss = torch.pow(1.0 - pt, self.gamma) * ce_per_sample
        else:
            loss = ce_per_sample

        if self.class_weight is not None:
            sample_w = self.class_weight[targets]
            loss = loss * sample_w
            return loss.sum() / sample_w.sum().clamp(min=1e-6)
        return loss.mean()


class MildAsymmetricLoss(nn.Module):
    """Calibrated Asymmetric Loss tailored for balanced 6-class multi-label classification."""

    def __init__(
        self,
        gamma_neg: float = 1.5,
        gamma_pos: float = 0.0,
        clip: float = 0.03,
        eps: float = 1e-7,
    ) -> None:
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        targets = targets.float()

        xs_pos = torch.sigmoid(logits)
        xs_neg = 1.0 - xs_pos
        if self.clip > 0.0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        los_pos = targets * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1.0 - targets) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg

        if self.gamma_neg > 0.0 or self.gamma_pos > 0.0:
            pt = xs_pos * targets + xs_neg * (1.0 - targets)
            one_sided_gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
            loss = loss * torch.pow((1.0 - pt).clamp(min=0.0), one_sided_gamma)
        return -loss.mean()


class V3MultiLabelSupConLoss(nn.Module):
    """Supervised Contrastive Loss (Khosla et al.) with exact V3_NEUTRAL_IDX=1 exclusion."""

    def __init__(
        self,
        temperature: float = 0.07,
        class_weight: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.temperature = temperature
        self.register_buffer("class_weight", class_weight if class_weight is not None else None)

    def forward(
        self,
        embeddings: torch.Tensor,
        primary_targets: torch.Tensor,
        multi_targets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            z = F.normalize(embeddings.float(), p=2, dim=-1)
            bsz = z.size(0)
            if bsz <= 1:
                return z.new_zeros(())

            device = z.device
            sim = torch.matmul(z, z.T) / self.temperature
            self_mask = torch.eye(bsz, dtype=torch.bool, device=device)
            sim_masked = sim.masked_fill(self_mask, -1e9)
            sim_max, _ = sim_masked.max(dim=1, keepdim=True)
            logits = sim - sim_max.detach()

            pos_mask = (primary_targets.unsqueeze(0) == primary_targets.unsqueeze(1)) & (~self_mask)
            if multi_targets is not None:
                em_m = multi_targets.float().clone()
                em_m[:, V3_NEUTRAL_IDX] = 0.0
                shared_em = torch.matmul(em_m, em_m.T) > 0.5
                pos_mask = pos_mask | (shared_em & (~self_mask))

            exp_logits = torch.exp(logits) * (~self_mask).float()
            log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp(min=1e-8))

            pos_counts = pos_mask.float().sum(dim=1)
            valid = pos_counts > 0
            if not valid.any():
                return z.new_zeros(())

            mean_log_prob_pos = (pos_mask.float() * log_prob).sum(dim=1) / pos_counts.clamp(min=1.0)
            loss_per_anchor = -mean_log_prob_pos[valid]

            if self.class_weight is not None:
                w = self.class_weight[primary_targets[valid]]
                return (loss_per_anchor * w).sum() / w.sum().clamp(min=1e-6)
            return loss_per_anchor.mean()


def compute_v3_rdrop_kl(
    primary_logits1: torch.Tensor,
    primary_logits2: torch.Tensor,
    multi_logits1: torch.Tensor,
    multi_logits2: torch.Tensor,
) -> torch.Tensor:
    """Symmetric KL divergence between two stochastic dropout passes (R-Drop, Liang et al., NeurIPS 2021)."""
    with torch.amp.autocast("cuda", enabled=False):
        l1 = primary_logits1.float()
        l2 = primary_logits2.float()
        p1 = F.log_softmax(l1, dim=-1)
        p2 = F.log_softmax(l2, dim=-1)
        kl_p = 0.5 * (F.kl_div(p1, p2.exp(), reduction="batchmean") + F.kl_div(p2, p1.exp(), reduction="batchmean"))

        m1 = torch.sigmoid(multi_logits1.float()).clamp(1e-6, 1.0 - 1e-6)
        m2 = torch.sigmoid(multi_logits2.float()).clamp(1e-6, 1.0 - 1e-6)
        kl_m1 = m1 * torch.log(m1 / m2) + (1.0 - m1) * torch.log((1.0 - m1) / (1.0 - m2))
        kl_m2 = m2 * torch.log(m2 / m1) + (1.0 - m2) * torch.log((1.0 - m2) / (1.0 - m1))
        kl_m = 0.5 * (kl_m1.mean() + kl_m2.mean())
        return kl_p + kl_m


class JointYemeniV3Loss(nn.Module):
    """Unified SOTA v3 Loss: Primary(LS-CE/Mild-Focal) + Hybrid BCE/ASL + Aux 11-Class Hierarchy + Exclusivity + SupCon."""

    def __init__(
        self,
        focal_gamma: float = 0.75,
        label_smoothing: float = 0.05,
        multilabel_weight: float = 1.4,
        asl_ratio: float = 0.35,
        consistency_weight: float = 0.25,
        exclusivity_weight: float = 0.15,
        aux_fine_weight: float = 0.35,
        hier_cons_weight: float = 0.10,
        supcon_weight: float = 0.14,
        supcon_temperature: float = 0.07,
        pos_weight: torch.Tensor | None = None,
        fine_pos_weight: torch.Tensor | None = None,
        primary_class_weight: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.multilabel_weight = multilabel_weight
        self.asl_ratio = asl_ratio
        self.consistency_weight = consistency_weight
        self.exclusivity_weight = exclusivity_weight
        self.aux_fine_weight = aux_fine_weight
        self.hier_cons_weight = hier_cons_weight
        self.supcon_weight = supcon_weight

        self.primary_loss = PrimaryFocalLabelSmoothingLoss(
            gamma=focal_gamma,
            label_smoothing=label_smoothing,
            class_weight=primary_class_weight,
        )
        self.asl = MildAsymmetricLoss(gamma_neg=1.5, gamma_pos=0.0, clip=0.03)
        self.supcon = V3MultiLabelSupConLoss(
            temperature=supcon_temperature,
            class_weight=primary_class_weight,
        )
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else None)
        self.register_buffer("fine_pos_weight", fine_pos_weight if fine_pos_weight is not None else None)
        self._emotion_indices = [i for i in range(V3_NUM_LABELS) if i != V3_NEUTRAL_IDX]

    def _noisy_or_coarse(self, fine_probs: torch.Tensor) -> torch.Tensor:
        cols: list[torch.Tensor] = []
        for f_idx in V3_COARSE_TO_FINE_INDICES:
            if len(f_idx) == 1:
                cols.append(fine_probs[:, f_idx[0]])
            else:
                cols.append(1.0 - torch.prod(1.0 - fine_probs[:, f_idx], dim=-1))
        return torch.stack(cols, dim=-1)

    def forward(
        self,
        primary_logits: torch.Tensor,
        multi_logits: torch.Tensor,
        primary_targets: torch.Tensor,
        multi_targets: torch.Tensor,
        fine_logits: torch.Tensor | None = None,
        fine_targets: torch.Tensor | None = None,
        proj_embeddings: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        primary_logits_f = primary_logits.float()
        multi_logits_f = multi_logits.float()
        multi_targets_f = multi_targets.float()

        # 1. Primary 6-class loss
        loss_primary = self.primary_loss(primary_logits_f, primary_targets)

        # 2. Multi-label 6-class hybrid loss
        loss_bce = F.binary_cross_entropy_with_logits(
            multi_logits_f, multi_targets_f, pos_weight=self.pos_weight
        )
        if self.asl_ratio > 0.0:
            loss_asl = self.asl(multi_logits_f, multi_targets_f)
            loss_multi = (1.0 - self.asl_ratio) * loss_bce + self.asl_ratio * loss_asl
        else:
            loss_multi = loss_bce

        # 3. Structural consistency + explicit NEUTRAL mutual exclusivity
        p_prim = F.softmax(primary_logits_f, dim=-1).detach()
        p_mult = torch.sigmoid(multi_logits_f)
        dom_violation = F.relu(p_prim - p_mult).pow(2).mean()
        neutral_align = (p_mult[:, V3_NEUTRAL_IDX] - p_prim[:, V3_NEUTRAL_IDX]).pow(2).mean()
        loss_cons = dom_violation + neutral_align

        max_emotion_p = p_mult[:, self._emotion_indices].max(dim=-1).values
        loss_excl = (p_mult[:, V3_NEUTRAL_IDX] * max_emotion_p).mean()

        # 4. Hierarchical 11-class fine-grained auxiliary supervision + noisy-OR coupling
        if self.aux_fine_weight > 0.0 and fine_logits is not None and fine_targets is not None:
            fine_logits_f = fine_logits.float()
            fine_targets_f = fine_targets.float()
            loss_fine = F.binary_cross_entropy_with_logits(
                fine_logits_f, fine_targets_f, pos_weight=self.fine_pos_weight
            )
            if self.hier_cons_weight > 0.0:
                p_fine = torch.sigmoid(fine_logits_f)
                p_hier = self._noisy_or_coarse(p_fine)
                loss_hier = 0.5 * (
                    (p_mult - p_hier.detach()).pow(2).mean()
                    + (p_hier - p_mult.detach()).pow(2).mean()
                )
            else:
                loss_hier = primary_logits_f.new_zeros(())
        else:
            loss_fine = primary_logits_f.new_zeros(())
            loss_hier = primary_logits_f.new_zeros(())

        # 5. Supervised Contrastive (SupCon)
        if self.supcon_weight > 0.0 and proj_embeddings is not None:
            loss_supcon = self.supcon(proj_embeddings, primary_targets, multi_targets_f)
        else:
            loss_supcon = primary_logits_f.new_zeros(())

        total = (
            loss_primary
            + self.multilabel_weight * loss_multi
            + self.consistency_weight * loss_cons
            + self.exclusivity_weight * loss_excl
            + self.aux_fine_weight * loss_fine
            + self.hier_cons_weight * loss_hier
            + self.supcon_weight * loss_supcon
        )
        return {
            "loss": total,
            "loss_primary": loss_primary.detach(),
            "loss_multi": loss_multi.detach(),
            "loss_fine": loss_fine.detach(),
            "loss_cons": loss_cons.detach(),
            "loss_supcon": loss_supcon.detach(),
        }
