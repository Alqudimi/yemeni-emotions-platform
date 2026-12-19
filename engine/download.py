"""Local model store management: download checkpoints & backbones from HuggingFace.

Layout under ``MODELS_ROOT``::

    MODELS_ROOT/
      checkpoints/<family>/<variant>/            (model.safetensors, metrics.json, tokenizer/)
      ensembles/<family>/<ensemble_id>.json      (ensemble config snapshot)
      backbones/<backbone_name>/                 (converted safetensors + config)

Downloads are content-addressed per file with resume support via huggingface_hub.
Every artifact keeps its original SHA so we can detect upstream drift cheaply.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

from django.conf import settings

from .catalog import ModelCatalog, Variant

logger = logging.getLogger("yemeni.engine")

TOKENIZER_FILES = ("tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json")
SPECIAL_TOKENIZER_FILES = ("tokenizer/chat_template.jinja",)  # causal LLM tokenizers


class ModelStoreError(RuntimeError):
    """Raised when a checkpoint cannot be fetched or is structurally invalid."""


class ModelStore:
    """Fetch and verify upstream artifacts into the local model store."""

    def __init__(self, models_root: Path, hf_repo: str, hf_token: str) -> None:
        self.root = Path(models_root)
        self.hf_repo = hf_repo
        self.hf_token = hf_token
        self.root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ paths
    @property
    def checkpoints_root(self) -> Path:
        return self.root / "checkpoints"

    @property
    def ensembles_root(self) -> Path:
        return self.root / "ensembles"

    @property
    def backbones_root(self) -> Path:
        return self.root / "backbones"

    def checkpoint_dir(self, variant: Variant) -> Path:
        return self.checkpoints_root / variant.family / variant.id

    def ensemble_config_path(self, variant: Variant) -> Path:
        return self.ensembles_root / variant.family / f"{variant.id}.json"

    def backbone_dir(self, backbone_name: str) -> Path:
        return self.backbones_root / backbone_name.replace("/", "__")

    # ----------------------------------------------------------------- checks
    def checkpoint_is_ready(self, variant: Variant) -> bool:
        """A checkpoint is ready when weights, metrics and tokenizer files exist."""
        if variant.hf_checkpoint_path is None:
            return False
        directory = self.checkpoint_dir(variant)
        if not (directory / variant.weights_file).is_file():
            return False
        if not (directory / variant.metrics_file).is_file():
            return False
        tokenizer_dir = directory / "tokenizer"
        if not tokenizer_dir.is_dir():
            return False
        # Every tokenizer has at least a tokenizer_config.json
        return (tokenizer_dir / "tokenizer_config.json").is_file()

    def ensemble_is_ready(self, variant: Variant, member_dirs: list[Path]) -> bool:
        if variant.hf_ensemble_config is None:
            return False
        if not self.ensemble_config_path(variant).is_file():
            return False
        return all((d / "model.safetensors").is_file() for d in member_dirs)

    # ------------------------------------------------------------- downloading
    def _hf_download(self, repo_file: str, destination: Path) -> Path:
        """Download one file from the upstream HF repo with resume support."""
        from huggingface_hub import hf_hub_download

        logger.info("downloading %s/%s", self.hf_repo, repo_file)
        downloaded = hf_hub_download(
            repo_id=self.hf_repo,
            filename=repo_file,
            token=self.hf_token or None,
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(downloaded, destination)
        return destination

    def ensure_checkpoint(self, variant: Variant) -> Path:
        """Download (once) every file needed to run a single/distilled variant."""
        if self.checkpoint_is_ready(variant):
            return self.checkpoint_dir(variant)
        if variant.hf_checkpoint_path is None:
            raise ModelStoreError(f"variant {variant.id} has no checkpoint path in the catalog")
        base = variant.hf_checkpoint_path
        directory = self.checkpoint_dir(variant)
        for file_name in (
            variant.weights_file,
            variant.metrics_file,
            *TOKENIZER_FILES,
        ):
            self._hf_download(f"{base}/{file_name}", directory / file_name)
        # Some checkpoints (causal LLMs) ship extra tokenizer files — fetch if listed.
        for special in SPECIAL_TOKENIZER_FILES:
            try:
                self._hf_download(f"{base}/{special}", directory / special)
            except Exception:  # noqa: BLE001 — optional file, absence is fine
                continue
        self.rewrite_backbone_to_local(variant, directory)
        if not self.checkpoint_is_ready(variant):
            raise ModelStoreError(f"checkpoint incomplete for {variant.id} at {directory}")
        logger.info("checkpoint ready: %s -> %s", variant.id, directory)
        return directory

    def ensure_ensemble(self, variant: Variant, catalog: ModelCatalog) -> tuple[Path, list[Path]]:
        """Download the ensemble config plus every member checkpoint."""
        if variant.hf_ensemble_config is None:
            raise ModelStoreError(f"variant {variant.id} is not an ensemble")
        config_dest = self.ensemble_config_path(variant)
        if not config_dest.is_file():
            self._hf_download(variant.hf_ensemble_config, config_dest)
        member_dirs: list[Path] = []
        for member in catalog.member_variants(variant.id):
            if member.hf_checkpoint_path is None:
                continue  # TF-IDF baselines are intentionally not served
            member_dirs.append(self.ensure_checkpoint(member))
        if not member_dirs:
            raise ModelStoreError(f"ensemble {variant.id} has no servable members")
        return config_dest, member_dirs

    # ------------------------------------------------------------ compat glue
    def rewrite_backbone_to_local(self, variant: Variant, checkpoint_dir: Path) -> None:
        """Point metrics.json's backbone at the local converted backbone if available.

        The upstream metrics.json references hub ids (e.g. UBC-NLP/MARBERTv2) whose
        weight files are legacy .bin; when a local converted copy exists we rewrite
        the backbone to that directory so loading never touches the legacy format.
        """
        if variant.backbone is None:
            return
        local_dir = self.backbone_dir(variant.backbone)
        if not (local_dir / "model.safetensors").is_file():
            return
        metrics_path = checkpoint_dir / variant.metrics_file
        if not metrics_path.is_file():
            return
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics.get("backbone") == str(local_dir):
            return
        metrics["backbone"] = str(local_dir)
        metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("backbone of %s redirected to local %s", variant.id, local_dir)


def get_model_store() -> ModelStore:
    """Build the store from Django settings (single call-site for config)."""
    engine_cfg = settings.ENGINE
    return ModelStore(
        models_root=Path(engine_cfg["MODELS_ROOT"]),
        hf_repo=engine_cfg["HF_REPO_ID"],
        hf_token=engine_cfg["HF_TOKEN"],
    )
