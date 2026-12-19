"""Step-by-step GitHub and HuggingFace Hub synchronization utilities.

Credentials are read strictly from `/content/.env` or environment variables and
never persisted into `.git/config` or repository files.

Author: Abdulaziz mohammed Alqudimi (Alqudimi)
Email: abodx1234freey@gmail.com
"""

from __future__ import annotations

import base64
import os
import subprocess
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi, get_token as hf_get_token

from .config import (
    AUTHOR_EMAIL,
    AUTHOR_NAME,
    AUTHOR_USERNAME,
    GITHUB_REPO,
    HF_DATASET_REPO,
    HF_MODEL_REPO,
    LABEL_ARABIC,
    LABEL_COLS,
    PROJECT_ROOT,
)

ENV_PATH = Path("/content/.env")


def load_credentials() -> tuple[str, str]:
    """Load GITHUB_TOKEN and HF_TOKEN cleanly from env, .env, gh CLI, or HF cache without printing them."""
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=False)
    gh_token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not gh_token:
        try:
            proc = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, check=False)
            if proc.returncode == 0 and proc.stdout.strip():
                gh_token = proc.stdout.strip()
        except FileNotFoundError:
            pass
    hf_token = os.environ.get("HF_TOKEN", "").strip() or (hf_get_token() or "").strip()
    if not gh_token or not hf_token:
        raise RuntimeError("Missing GITHUB_TOKEN or HF_TOKEN in environment, gh CLI, or HF cache")
    return gh_token, hf_token


def git_commit_and_push(commit_message: str, branch: str = "main") -> None:
    """Stage tracked/new non-ignored project files, commit with author metadata, and push."""
    gh_token, _ = load_credentials()

    def _run(cmd: list[str], extra_env: dict[str, str] | None = None) -> str:
        env = os.environ.copy()
        if extra_env:
            env.update(extra_env)
        proc = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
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

    _run(["git", "add", "-A"])
    status = _run(["git", "status", "--porcelain"])
    if status:
        _run(["git", "commit", "-m", commit_message])

    basic = base64.b64encode(f"x-access-token:{gh_token}".encode()).decode()
    auth_arg = f"http.https://github.com/.extraheader=AUTHORIZATION: basic {basic}"
    push_cmd = ["git", "-c", auth_arg, "push", "-u", "origin", branch]
    try:
        _run(push_cmd)
    except RuntimeError:
        # Handle concurrent remote updates cleanly via rebase + single retry
        _run(["git", "-c", auth_arg, "pull", "--rebase", "origin", branch])
        _run(push_cmd)
    print(f"[GitHub] Synced commit to https://github.com/{GITHUB_REPO} ({branch}): {commit_message}")


def hf_upload_folder(
    local_dir: Path,
    path_in_repo: str = "",
    commit_message: str = "Update model artifacts",
    ignore_patterns: list[str] | None = None,
) -> None:
    """Upload a local folder to the private HuggingFace model repository."""
    _, hf_token = load_credentials()
    api = HfApi(token=hf_token)
    api.upload_folder(
        repo_id=HF_MODEL_REPO,
        repo_type="model",
        folder_path=str(local_dir),
        path_in_repo=path_in_repo,
        commit_message=commit_message,
        ignore_patterns=ignore_patterns or ["*.pyc", "__pycache__/*"],
    )
    print(f"[HuggingFace] Uploaded {local_dir} -> https://huggingface.co/{HF_MODEL_REPO}/{path_in_repo}")


def hf_upload_file(
    local_path: Path,
    path_in_repo: str,
    commit_message: str = "Update file",
) -> None:
    """Upload a single file to the private HuggingFace model repository."""
    _, hf_token = load_credentials()
    api = HfApi(token=hf_token)
    api.upload_file(
        repo_id=HF_MODEL_REPO,
        repo_type="model",
        path_or_fileobj=str(local_path),
        path_in_repo=path_in_repo,
        commit_message=commit_message,
    )
    print(f"[HuggingFace] Uploaded {local_path.name} -> https://huggingface.co/{HF_MODEL_REPO}/{path_in_repo}")


def write_checkpoint_documentation(model_dir: Path, summary: dict) -> Path:
    """Generate a rich bilingual README.md documentation inside a trained model's dedicated folder."""
    run_name = summary.get("run_name", summary.get("model", model_dir.name))
    backbone = summary.get("backbone", summary.get("model", run_name))
    params_m = summary.get("params_millions", "N/A")
    elapsed = summary.get("elapsed_minutes", round(summary.get("elapsed_sec", 0) / 60.0, 2))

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
    for c in LABEL_COLS:
        pc = summary["test"]["per_class"][c]
        per_class_rows.append(
            f"| `{c}` | {LABEL_ARABIC[c]} | {pc['primary_precision']*100:.2f}% | "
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
    n_val = int(split_sizes.get("validation") or sum(summary["validation"]["per_class"][c]["primary_support"] for c in LABEL_COLS))
    n_test = int(split_sizes.get("test") or sum(summary["test"]["per_class"][c]["primary_support"] for c in LABEL_COLS))
    n_train = int(split_sizes.get("train") or 0)
    ds_ver = summary.get("dataset_version", "v1.1-gold-dedup-exact")
    split_desc = f"{n_train:,} train / {n_val:,} val / {n_test:,} test" if n_train else f"{n_val:,} val / {n_test:,} test"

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
---

# Checkpoint Documentation: `{run_name}`
# توثيق النموذج: `{run_name}`

- **Backbone / Model:** `{backbone}`
- **Parameters:** `{params_m}M`
- **Training Time:** `{elapsed} min`
- **Developer / المطور:** {AUTHOR_NAME} (`{AUTHOR_USERNAME}`)
- **Email:** `{AUTHOR_EMAIL}`
- **Source Dataset:** [`{HF_DATASET_REPO}`](https://huggingface.co/datasets/{HF_DATASET_REPO}/tree/main/processed/v1.1) (`{ds_ver}`: {split_desc}, 0 cross-split near-duplicates)
- **GitHub Repository:** [`{GITHUB_REPO}`](https://github.com/{GITHUB_REPO})
- **Hugging Face Repo Folder:** `checkpoints/{run_name}/`

---

## Verified Performance Summary (Zero-Leakage Evaluation on YEME v1.1)

| Metric | Validation (`n={n_val:,}`) | Held-Out Test (`n={n_test:,}`) |
| :--- | ---: | ---: |
| **Multi-Label Element-wise Accuracy (`1 - Hamming`)** | `{vm['element_accuracy']*100:.2f}%` | **`{tm['element_accuracy']*100:.2f}%`** |
| **Primary 13-Class Accuracy** | `{vp['accuracy']*100:.2f}%` | **`{tp['accuracy']*100:.2f}%`** |
| **Top-2 Primary Accuracy** | `{vp['top2_accuracy']*100:.2f}%` | **`{tp['top2_accuracy']*100:.2f}%`** |
| **Top-3 Primary Accuracy** | `{vp['top3_accuracy']*100:.2f}%` | **`{tp['top3_accuracy']*100:.2f}%`** |
| **Primary Weighted-F1** | `{vp['weighted_f1']*100:.2f}%` | **`{tp['weighted_f1']*100:.2f}%`** |
| **Primary Macro-F1** | `{vp['macro_f1']*100:.2f}%` | **`{tp['macro_f1']*100:.2f}%`** |
| **Multi-Label Micro-F1** | `{vm['micro_f1']*100:.2f}%` | **`{tm['micro_f1']*100:.2f}%`** |
| **Multi-Label Macro-F1** | `{vm['macro_f1']*100:.2f}%` | **`{tm['macro_f1']*100:.2f}%`** |
| **Multi-Label Samples-F1** | `{vm['samples_f1']*100:.2f}%` | **`{tm['samples_f1']*100:.2f}%`** |
| **Exact Multi-Label Subset Accuracy** | `{vm['exact_subset_accuracy']*100:.2f}%` | **`{tm['exact_subset_accuracy']*100:.2f}%`** |
| **Macro mAP / Macro ROC-AUC** | `{vm['map_macro']*100:.2f}%` / `{vm['roc_auc_macro']*100:.2f}%` | **`{tm['map_macro']*100:.2f}%` / `{tm['roc_auc_macro']*100:.2f}%`** |
| **Primary Log-Loss / Calibration ECE** | `{vp['log_loss']:.4f}` / `{vp['ece']:.4f}` | **`{tp['log_loss']:.4f}` / `{tp['ece']:.4f}`** |

- **Post-Processing (fitted strictly on Validation):** `temperature = {pp.get('temperature', 1.0):.4f}`, `fusion_alpha = {pp.get('fusion_alpha', 0.0):.2f}`

---

## Per-Class Held-Out Test Performance (13 Yemeni Emotion Classes)

{chr(10).join(per_class_rows)}

---

{hist_section}
{cfg_section}
## Included Files in `checkpoints/{run_name}/`
- `model.safetensors`: Best validation EMA/RAW dual-head model weights (Transformer runs)
- `tokenizer/`: Full tokenizer vocabulary & configuration
- `logits.npz`: Validation & held-out Test primary + multi-label logits for reproducible ensembling
- `metrics.json`: Complete structured metrics, per-class scores, and threshold parameters
- `README.md`: This comprehensive checkpoint documentation card
"""
    doc_path = model_dir / "README.md"
    doc_path.write_text(doc, encoding="utf-8")
    return doc_path
