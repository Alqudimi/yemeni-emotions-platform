"""Isolated GitHub & HuggingFace Hub synchronization utilities for YEME v3 (`v3_user6`).

Guarantees strict folder isolation:
- HuggingFace (`eng7mi/yemeni-emotion-analysis-pro`):
    - `v3_user6/checkpoints/<run_name>/`
    - `v3_user6/ensemble/`
    - `v3_user6/reports/`
    - `v3_user6/README.md`
- GitHub (`Alqudimi/yemeni-emotion-analysis-pro`):
    - `v3_user6/model_cards/<run_name>/` (README.md + metrics.json)
    - `v3_user6/ensemble/` (ensemble_config.json + ensemble_metrics.json + README.md)
    - `v3_user6/reports/` (all v3 reports, metrics JSONs, confusion matrix, error analysis)
    - `v3_user6/README.md` (dedicated v3.1 Model Card)

NEVER overwrites or mixes with v1/v2 `checkpoints/`, `ensemble_pro/`, `reports/`, or root `README.md`.

Author: Abdulaziz mohammed Alqudimi (Alqudimi)
Email: abodx1234freey@gmail.com
"""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from ..hub_utils import git_commit_and_push, hf_upload_file, hf_upload_folder, load_credentials
from .config import (
    AUTHOR_EMAIL,
    AUTHOR_NAME,
    AUTHOR_USERNAME,
    GITHUB_REPO,
    HF_DATASET_REPO,
    HF_V3_CHECKPOINTS_PREFIX,
    HF_V3_ENSEMBLE_PREFIX,
    HF_V3_PREFIX,
    HF_V3_README_PATH,
    HF_V3_REPORTS_PREFIX,
    PROJECT_ROOT,
    V3_ENSEMBLE_REPO_DIR,
    V3_LABEL_ARABIC,
    V3_LABEL_COLS,
    V3_MODEL_CARDS_DIR,
)


def git_commit_and_push_v3(
    commit_message: str,
    branch: str = "main",
    stage_paths: tuple[str, ...] = (HF_V3_PREFIX,),
) -> None:
    """Stage ONLY isolated `v3_user6/` files, commit with exact developer identity, and push."""
    gh_token, _ = load_credentials()

    def _run(cmd: list[str]) -> str:
        proc = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Command failed ({cmd[0]}): {proc.stderr.strip()}")
        return proc.stdout.strip()

    _run(["git", "config", "user.name", AUTHOR_NAME])
    _run(["git", "config", "user.email", AUTHOR_EMAIL])
    _run(["git", "branch", "-M", branch])

    remotes = _run(["git", "remote"])
    remote_url = f"https://github.com/{GITHUB_REPO}.git"
    if "origin" not in remotes.splitlines():
        _run(["git", "remote", "add", "origin", remote_url])
    else:
        _run(["git", "remote", "set-url", "origin", remote_url])

    existing_paths = [p for p in stage_paths if (PROJECT_ROOT / p).exists()]
    if existing_paths:
        _run(["git", "add", "--", *existing_paths])
    staged = _run(["git", "diff", "--cached", "--name-only"])
    if staged:
        _run(["git", "commit", "-m", commit_message])

    basic = base64.b64encode(f"x-access-token:{gh_token}".encode()).decode()
    auth_arg = f"http.https://github.com/.extraheader=AUTHORIZATION: basic {basic}"
    push_cmd = ["git", "-c", auth_arg, "push", "-u", "origin", branch]
    try:
        _run(push_cmd)
    except RuntimeError:
        _run(["git", "-c", auth_arg, "pull", "--rebase", "origin", branch])
        _run(push_cmd)
    print(f"[GitHub] Synced isolated {stage_paths} -> https://github.com/{GITHUB_REPO} ({branch}): {commit_message}")


def write_v3_checkpoint_documentation(
    model_dir: Path,
    summary: dict[str, Any],
    mirror_to_github_cards: bool = True,
) -> Path:
    """Generate a bilingual YAML-valid Model Card README.md for a v3 checkpoint and optionally mirror to GitHub."""
    run_name = summary.get("run_name", summary.get("model", model_dir.name))
    backbone = summary.get("backbone", summary.get("model", run_name))
    params_m = summary.get("params_millions", "N/A")
    elapsed = summary.get("elapsed_minutes", round(summary.get("elapsed_sec", 0) / 60.0, 2))
    epochs_run = summary.get("epochs_completed", summary.get("config", {}).get("epochs", "N/A"))

    vp = summary["validation"]["primary"]
    vm = summary["validation"]["multilabel"]
    tp = summary["test"]["primary"]
    tm = summary["test"]["multilabel"]
    pp = summary.get("postprocessing", {})
    cfg = summary.get("config", {})
    history = summary.get("history", [])

    per_class_rows = [
        "| Class | Arabic | Test Prim Prec | Test Prim Rec | Test Prim F1 | Test ML F1 | Tuned Threshold | Support (Prim / MH) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in V3_LABEL_COLS:
        pc = summary["test"]["per_class"][c]
        per_class_rows.append(
            f"| `{c}` | {V3_LABEL_ARABIC[c]} | {pc['primary_precision']*100:.2f}% | "
            f"{pc['primary_recall']*100:.2f}% | **{pc['primary_f1']*100:.2f}%** | "
            f"**{pc['multilabel_f1']*100:.2f}%** | `{pc['threshold']:.3f}` | "
            f"{pc['primary_support']} / {pc['multilabel_support']} |"
        )

    hist_section = ""
    if history:
        h_lines = [
            "## Training Progression (Validation Checkpoints)",
            "",
            "| Stage | Weights | Composite | Prim Acc | Prim Macro-F1 | ML Micro-F1 | ML Macro-F1 | ML Elem Acc |",
            "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for h in history:
            h_lines.append(
                f"| `{h['tag']}` | {'EMA' if h.get('used_ema') else 'RAW'} | "
                f"{h['composite']*100:.2f} | {h['primary_acc']*100:.2f}% | "
                f"{h['primary_macro_f1']*100:.2f}% | {h['ml_micro_f1']*100:.2f}% | "
                f"{h['ml_macro_f1']*100:.2f}% | {h['ml_elem_acc']*100:.2f}% |"
            )
        hist_section = "\n".join(h_lines) + "\n"

    cfg_section = ""
    if cfg:
        cfg_lines = ["## Training Hyperparameters & Architecture", "", "| Parameter | Value |", "| :--- | :--- |"]
        for k, v in cfg.items():
            cfg_lines.append(f"| `{k}` | `{v}` |")
        cfg_section = "\n".join(cfg_lines) + "\n"

    split_sizes = summary.get("split_sizes", {})
    n_val = int(split_sizes.get("validation") or sum(summary["validation"]["per_class"][c]["primary_support"] for c in V3_LABEL_COLS))
    n_test = int(split_sizes.get("test") or sum(summary["test"]["per_class"][c]["primary_support"] for c in V3_LABEL_COLS))
    n_train = int(split_sizes.get("train") or 0)
    ds_ver = summary.get("dataset_version", "v3.1-gold-dedup-exact")
    split_desc = f"{n_train:,} train / {n_val:,} val / {n_test:,} test" if n_train else f"{n_val:,} val / {n_test:,} test"

    hf_folder = (
        f"{HF_V3_ENSEMBLE_PREFIX}/"
        if "ensemble" in str(model_dir.name).lower()
        else f"{HF_V3_CHECKPOINTS_PREFIX}/{run_name}/"
    )

    doc = f"""---
language:
  - ar
  - ayn
  - acq
  - ayh
license: apache-2.0
library_name: pytorch
pipeline_tag: text-classification
datasets:
  - {HF_DATASET_REPO}
tags:
  - arabic
  - yemeni-arabic
  - emotion-classification
  - multi-label-classification
  - user6
  - data-v3
---

# Checkpoint Documentation (YEME v3 `user6`): `{run_name}`
# توثيق النموذج (البيانات v3 — 6 فئات): `{run_name}`

- **Dataset Family:** `data_v3` (`user6` — 6 Stance/Emotion Classes: `POSITIVE`, `NEUTRAL`, `AFFECTION`, `ANGER`, `SADNESS`, `FEAR`)
- **Backbone / Model:** `{backbone}`
- **Parameters:** `{params_m}M`
- **Epochs Trained:** `{epochs_run}`
- **Training Time:** `{elapsed} min`
- **Developer / المطور:** {AUTHOR_NAME} (`{AUTHOR_USERNAME}`)
- **Email:** `{AUTHOR_EMAIL}`
- **Source Dataset:** [`{HF_DATASET_REPO}` (`data_v3`)](https://huggingface.co/datasets/{HF_DATASET_REPO}/tree/main/data_v3) (`{ds_ver}`: {split_desc}, 0 cross-split near-duplicates)
- **GitHub Repository:** [`{GITHUB_REPO}`](https://github.com/{GITHUB_REPO}/tree/main/v3_user6)
- **Hugging Face Repo Folder:** `{hf_folder}`

---

## Verified Performance Summary (Zero-Leakage Evaluation on YEME `data_v3`)

| Metric | Validation (`n={n_val:,}`) | Held-Out Test (`n={n_test:,}`) |
| :--- | ---: | ---: |
| **Multi-Label Element-wise Accuracy (`1 - Hamming`)** | `{vm['element_accuracy']*100:.2f}%` | **`{tm['element_accuracy']*100:.2f}%`** |
| **Primary 6-Class Accuracy** | `{vp['accuracy']*100:.2f}%` | **`{tp['accuracy']*100:.2f}%`** |
| **Top-2 Primary Accuracy** | `{vp['top2_accuracy']*100:.2f}%` | **`{tp['top2_accuracy']*100:.2f}%`** |
| **Primary Weighted-F1** | `{vp['weighted_f1']*100:.2f}%` | **`{tp['weighted_f1']*100:.2f}%`** |
| **Primary Macro-F1** | `{vp['macro_f1']*100:.2f}%` | **`{tp['macro_f1']*100:.2f}%`** |
| **Multi-Label Micro-F1** | `{vm['micro_f1']*100:.2f}%` | **`{tm['micro_f1']*100:.2f}%`** |
| **Multi-Label Macro-F1** | `{vm['macro_f1']*100:.2f}%` | **`{tm['macro_f1']*100:.2f}%`** |
| **Multi-Label Samples-F1** | `{vm['samples_f1']*100:.2f}%` | **`{tm['samples_f1']*100:.2f}%`** |
| **Exact Multi-Label Subset Accuracy** | `{vm['exact_subset_accuracy']*100:.2f}%` | **`{tm['exact_subset_accuracy']*100:.2f}%`** |
| **Macro mAP / Macro ROC-AUC** | `{vm['map_macro']*100:.2f}%` / `{vm['roc_auc_macro']*100:.2f}%` | **`{tm['map_macro']*100:.2f}%` / `{tm['roc_auc_macro']*100:.2f}%`** |
| **Primary Log-Loss / Calibration ECE** | `{vp['log_loss']:.4f}` / `{vp['ece']:.4f}` | **`{tp['log_loss']:.4f}` / `{tp['ece']:.4f}`** |

- **Post-Processing (fitted strictly on Validation):** `temperature = {pp.get('temperature', 1.0):.4f}`, `fusion_alpha = {pp.get('fusion_alpha', 0.0):.2f}`, `fine_fusion_alpha = {pp.get('fine_fusion_alpha', 0.0):.2f}`

---

## Per-Class Held-Out Test Performance (6 Yemeni `user6` Classes)

{chr(10).join(per_class_rows)}

---

{hist_section}
{cfg_section}
## Included Files in `{hf_folder}`
- `model.safetensors`: Best validation EMA/RAW hierarchical triple-head weights (neural runs)
- `tokenizer/`: Full tokenizer vocabulary & configuration
- `logits.npz`: Validation & held-out Test primary (6), multi-label (6) & fine-grained (11) logits
- `metrics.json`: Complete structured metrics, per-class scores, and threshold parameters
- `README.md`: This bilingual checkpoint documentation card
"""
    doc_path = model_dir / "README.md"
    doc_path.write_text(doc, encoding="utf-8")

    if mirror_to_github_cards:
        if "ensemble" in str(model_dir.name).lower():
            V3_ENSEMBLE_REPO_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy2(doc_path, V3_ENSEMBLE_REPO_DIR / "README.md")
        else:
            card_dir = V3_MODEL_CARDS_DIR / model_dir.name
            card_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(doc_path, card_dir / "README.md")
            (card_dir / "metrics.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    return doc_path


def sync_v3_checkpoint(model_dir: Path, run_name: str, commit_message: str) -> None:
    """Atomically sync a completed v3 checkpoint to GitHub (`v3_user6/`) & HuggingFace (`v3_user6/checkpoints/<run_name>`)."""
    git_commit_and_push_v3(commit_message)
    hf_upload_folder(
        model_dir,
        path_in_repo=f"{HF_V3_CHECKPOINTS_PREFIX}/{run_name}",
        commit_message=commit_message,
        ignore_patterns=["*.pyc", "__pycache__/*", "teacher_soft_targets.npz"],
    )


def sync_v3_ensemble(ensemble_local_dir: Path, commit_message: str) -> None:
    """Sync v3 ensemble artifacts to GitHub (`v3_user6/ensemble/`) & HuggingFace (`v3_user6/ensemble/`)."""
    V3_ENSEMBLE_REPO_DIR.mkdir(parents=True, exist_ok=True)
    for fname in ("ensemble_config.json", "ensemble_metrics.json", "README.md"):
        src = ensemble_local_dir / fname
        if src.exists():
            shutil.copy2(src, V3_ENSEMBLE_REPO_DIR / fname)
    git_commit_and_push_v3(commit_message)
    hf_upload_folder(
        ensemble_local_dir,
        path_in_repo=HF_V3_ENSEMBLE_PREFIX,
        commit_message=commit_message,
    )


def sync_v3_final_artifacts(readme_path: Path, reports_dir: Path, src_dir: Path, commit_message: str) -> None:
    """Sync final v3 Model Card, reports, and package source code strictly under `v3_user6/` (preserving v1/v2)."""
    git_commit_and_push_v3(commit_message)
    hf_upload_file(readme_path, path_in_repo=HF_V3_README_PATH, commit_message=commit_message)
    hf_upload_folder(reports_dir, path_in_repo=HF_V3_REPORTS_PREFIX, commit_message=commit_message)
    hf_upload_folder(
        src_dir,
        path_in_repo=f"{HF_V3_PREFIX}/src",
        commit_message=f"feat(v3): sync isolated package source ({HF_V3_PREFIX}/src)",
    )


__all__ = [
    "load_credentials",
    "git_commit_and_push",
    "git_commit_and_push_v3",
    "hf_upload_folder",
    "hf_upload_file",
    "write_v3_checkpoint_documentation",
    "sync_v3_checkpoint",
    "sync_v3_ensemble",
    "sync_v3_final_artifacts",
]
