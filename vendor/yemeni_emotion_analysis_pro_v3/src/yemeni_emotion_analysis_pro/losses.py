"""SOTA v2.0 Multi-Task Loss Suite for Imbalanced Yemeni Multi-Emotion Classification.

Combines:
1. Class-Balanced Focal Loss with Label Smoothing for Primary 13-class Emotion
   (Cui et al. effective-number weighting + Lin et al. focal modulation + label smoothing).
2. Hybrid Weighted BCE + Asymmetric Loss (Ridnik et al., ICCV 2021) for 13-class Multi-Labeling.
3. Supervised Contrastive Learning (SupCon, Khosla et al., NeurIPS 2020) on L2-normalized
   projection embeddings, pulling same-emotion Yemeni texts together & sharpening confusable boundaries.
4. Structural Consistency Regularization aligning Primary Softmax & Multi-Label Sigmoid
   (enforcing NEUTRAL exclusivity & primary-in-multilabel dominance).
5. Optional R-Drop symmetric KL-divergence consistency (Liang et al., NeurIPS 2021).

All losses compute in float32 for rock-solid numerical stability under FP16 AMP.

Author: Abdulaziz mohammed Alqudimi (Alqudimi)
Email: abodx1234freey@gmail.com
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import NEUTRAL_IDX, NUM_LABELS


def compute_effective_class_weights(
    counts: np.ndarray,
    beta: float = 0.999,
    power: float = 0.35,
    max_ratio: float = 4.5,
) -> np.ndarray:
    """Compute smoothed Effective-Number class weights (Cui et al., CVPR 2019).

    Blends inverse effective-number weighting with a power damper & cap so ultra-rare
    classes (`surprise`, `fear_anxiety`, `gratitude`) get strong gradient amplification
    without degrading overall head-class accuracy (`humor`, `NEUTRAL`).
    """
    counts_f = np.maximum(counts.astype(np.float64), 1.0)
    if beta > 0.0:
        eff_num = 1.0 - np.power(beta, counts_f)
        raw_w = (1.0 - beta) / np.maximum(eff_num, 1e-12)
    else:
        raw_w = counts_f.max() / counts_f
    raw_w = raw_w / np.min(raw_w)
    w = np.clip(np.power(raw_w, power), 1.0, max_ratio)
    w = w / w.mean()
    return w.astype(np.float32)


class ClassBalancedFocalLabelSmoothingLoss(nn.Module):
    """Class-Balanced Multi-Class Focal Loss with Label Smoothing (AMP-FP32 safe)."""

    def __init__(
        self,
        gamma: float = 1.5,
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
        probs = log_probs.exp()

        # True-class probability for focal modulation (1 - p_t)^gamma
        pt = probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1).clamp(1e-6, 1.0)
        focal_factor = torch.pow(1.0 - pt, self.gamma)

        # Label-smoothed target distribution
        with torch.no_grad():
            smooth_targets = torch.full_like(log_probs, self.label_smoothing / max(num_classes - 1, 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)

        ce_per_sample = -(smooth_targets * log_probs).sum(dim=-1)
        loss = focal_factor * ce_per_sample

        if self.class_weight is not None:
            sample_w = self.class_weight[targets]
            loss = loss * sample_w
            return loss.sum() / sample_w.sum().clamp(min=1e-6)
        return loss.mean()


class AsymmetricLoss(nn.Module):
    """Asymmetric Focal Loss for Imbalanced Multi-Label Classification (Ridnik et al., ICCV 2021)."""

    def __init__(
        self,
        gamma_neg: float = 2.0,
        gamma_pos: float = 0.0,
        clip: float = 0.05,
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

        if self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        los_pos = targets * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1.0 - targets) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg

        if self.gamma_neg > 0 or self.gamma_pos > 0:
            pt0 = xs_pos * targets
            pt1 = xs_neg * (1.0 - targets)
            pt = pt0 + pt1
            one_sided_gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
            one_sided_w = torch.pow((1.0 - pt).clamp(min=0.0), one_sided_gamma)
            loss = loss * one_sided_w

        return -loss.mean()


class MultiLabelSupConLoss(nn.Module):
    """Supervised Contrastive Loss (Khosla et al., NeurIPS 2020) adapted for Multi-Emotion Text.

    Pairs sharing the same primary emotion (or any shared non-NEUTRAL multi-label emotion)
    attract in hyperspherical space, while different emotions repel. Rare-class anchors
    optionally receive class weighting so minority clusters separate sharply.
    """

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
            # embeddings: [B, D], assumed already L2-normalized (or re-normalized here safely)
            z = F.normalize(embeddings.float(), p=2, dim=-1)
            bsz = z.size(0)
            if bsz <= 1:
                return z.new_zeros(())

            device = z.device
            # Pairwise cosine similarity / tau
            sim = torch.matmul(z, z.T) / self.temperature  # [B, B]
            # Numerical stability: subtract row max excluding self
            self_mask = torch.eye(bsz, dtype=torch.bool, device=device)
            sim_masked = sim.masked_fill(self_mask, -1e9)
            sim_max, _ = sim_masked.max(dim=1, keepdim=True)
            logits = sim - sim_max.detach()

            # Positive mask: same primary emotion (strictly excluding self)
            pos_mask = (primary_targets.unsqueeze(0) == primary_targets.unsqueeze(1)) & (~self_mask)

            # Optionally include soft multi-label overlap positives (excluding NEUTRAL)
            if multi_targets is not None:
                em_m = multi_targets.float().clone()
                em_m[:, NEUTRAL_IDX] = 0.0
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


def compute_rdrop_kl(
    logits1: torch.Tensor,
    logits2: torch.Tensor,
    is_multilabel: bool = False,
) -> torch.Tensor:
    """Symmetric KL divergence between two stochastic dropout passes (R-Drop)."""
    l1 = logits1.float()
    l2 = logits2.float()
    if not is_multilabel:
        p1 = F.log_softmax(l1, dim=-1)
        p2 = F.log_softmax(l2, dim=-1)
        q1 = p1.exp()
        q2 = p2.exp()
        kl1 = F.kl_div(p1, q2, reduction="batchmean")
        kl2 = F.kl_div(p2, q1, reduction="batchmean")
        return 0.5 * (kl1 + kl2)
    else:
        p1 = torch.sigmoid(l1).clamp(1e-6, 1.0 - 1e-6)
        p2 = torch.sigmoid(l2).clamp(1e-6, 1.0 - 1e-6)
        kl1 = p1 * torch.log(p1 / p2) + (1.0 - p1) * torch.log((1.0 - p1) / (1.0 - p2))
        kl2 = p2 * torch.log(p2 / p1) + (1.0 - p2) * torch.log((1.0 - p2) / (1.0 - p1))
        return 0.5 * (kl1.mean() + kl2.mean())


class JointYemeniEmotionLoss(nn.Module):
    """Unified SOTA v2.0 Loss: CB-Focal+LS + Hybrid ASL/BCE + SupCon + Rubric Consistency."""

    def __init__(
        self,
        focal_gamma: float = 1.5,
        label_smoothing: float = 0.05,
        multilabel_weight: float = 1.5,
        asl_ratio: float = 0.45,
        consistency_weight: float = 0.25,
        supcon_weight: float = 0.15,
        supcon_temperature: float = 0.07,
        pos_weight: torch.Tensor | None = None,
        primary_class_weight: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.focal_gamma = focal_gamma
        self.label_smoothing = label_smoothing
        self.multilabel_weight = multilabel_weight
        self.asl_ratio = asl_ratio
        self.consistency_weight = consistency_weight
        self.supcon_weight = supcon_weight

        self.primary_focal = ClassBalancedFocalLabelSmoothingLoss(
            gamma=focal_gamma,
            label_smoothing=label_smoothing,
            class_weight=primary_class_weight,
        )
        self.asl = AsymmetricLoss(gamma_neg=2.0, gamma_pos=0.0, clip=0.05)
        self.supcon = MultiLabelSupConLoss(
            temperature=supcon_temperature,
            class_weight=primary_class_weight,
        )
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else None)

    def forward(
        self,
        primary_logits: torch.Tensor,
        multi_logits: torch.Tensor,
        primary_targets: torch.Tensor,
        multi_targets: torch.Tensor,
        proj_embeddings: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        primary_logits_f = primary_logits.float()
        multi_logits_f = multi_logits.float()
        multi_targets_f = multi_targets.float()

        # 1. Primary dominant emotion: Class-Balanced Focal Loss with Label Smoothing
        loss_primary = self.primary_focal(primary_logits_f, primary_targets)

        # 2. Multi-label hybrid loss: Weighted BCE + Asymmetric Focal Loss
        loss_bce = F.binary_cross_entropy_with_logits(
            multi_logits_f,
            multi_targets_f,
            pos_weight=self.pos_weight,
        )
        loss_asl = self.asl(multi_logits_f, multi_targets_f)
        loss_multi = (1.0 - self.asl_ratio) * loss_bce + self.asl_ratio * loss_asl

        # 3. Structural consistency between Primary Softmax and Multi-Label Sigmoid
        p_prim = F.softmax(primary_logits_f, dim=-1).detach()
        p_mult = torch.sigmoid(multi_logits_f)
        dom_violation = F.relu(p_prim - p_mult).pow(2).mean()
        neutral_align = (p_mult[:, NEUTRAL_IDX] - p_prim[:, NEUTRAL_IDX]).pow(2).mean()
        loss_cons = dom_violation + neutral_align

        # 4. Supervised Contrastive Learning (SupCon) on L2-normalized projection head
        if self.supcon_weight > 0.0 and proj_embeddings is not None:
            loss_supcon = self.supcon(proj_embeddings, primary_targets, multi_targets_f)
        else:
            loss_supcon = primary_logits_f.new_zeros(())

        total = (
            loss_primary
            + self.multilabel_weight * loss_multi
            + self.consistency_weight * loss_cons
            + self.supcon_weight * loss_supcon
        )
        return {
            "loss": total,
            "loss_primary": loss_primary.detach(),
            "loss_multi": loss_multi.detach(),
            "loss_cons": loss_cons.detach(),
            "loss_supcon": loss_supcon.detach(),
        }
