"""Backbone compatibility: convert legacy .bin hub checkpoints to safetensors.

The upstream Yemeni emotion models build on Arabic backbones (MARBERTv2,
CAMeLBERT, QARiB, SaudiBERT, AraBERTv02, AraELECTRA, mDeBERTa...) that were
published as legacy ``pytorch_model.bin`` files. torch >= 2.6 loads these with
``weights_only=True`` by default and refuses the old serialization format,
which breaks ``AutoModel.from_pretrained`` at inference time.

This module converts each needed backbone exactly once into
``MODELS_ROOT/backbones/<name>/model.safetensors`` plus its config, so the
runtime never depends on legacy pickle files. Conversion is performed with
``weights_only=False`` on demand: these are well-known, official research
orgs (UBC-NLP, CAMeL-Lab, QCRI, aub-mind, UBC) and the files are fetched
directly from their HuggingFace repositories.
"""

from __future__ import annotations

import logging
from pathlib import Path

from django.conf import settings

logger = logging.getLogger("yemeni.engine")


class BackboneConversionError(RuntimeError):
    """Raised when a backbone cannot be downloaded or converted."""


def backbone_is_converted(backbone_dir: Path) -> bool:
    return (backbone_dir / "model.safetensors").is_file() and (backbone_dir / "config.json").is_file()


def convert_backbone(backbone_id: str, output_dir: Path) -> Path:
    """Download ``backbone_id`` from the HF hub and store it as safetensors.

    Shared/duplicated tensors (e.g. tied CLS heads) are de-duplicated because
    safetensors forbids aliased storage.
    """
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import save_file

    if backbone_is_converted(output_dir):
        return output_dir

    logger.info("converting backbone %s -> %s", backbone_id, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bin_path = hf_hub_download(repo_id=backbone_id, filename="pytorch_model.bin")
    state = torch.load(bin_path, map_location="cpu", weights_only=False)

    seen_ptrs: set[int] = set()
    deduped: dict[str, "torch.Tensor"] = {}
    for name, tensor in state.items():
        if not torch.is_tensor(tensor):
            continue
        pointer = tensor.data_ptr()
        if pointer in seen_ptrs:
            continue
        seen_ptrs.add(pointer)
        deduped[name] = tensor.detach().cpu().contiguous().clone()
    if not deduped:
        raise BackboneConversionError(f"no tensors found in {backbone_id} checkpoint")

    save_file(deduped, str(output_dir / "model.safetensors"))

    from transformers import AutoConfig

    AutoConfig.from_pretrained(backbone_id).save_pretrained(str(output_dir))
    logger.info("backbone converted: %s (%d tensors)", backbone_id, len(deduped))
    return output_dir


def ensure_backbone(backbone_id: str | None) -> Path | None:
    """Return a local safetensors backbone dir for ``backbone_id`` (or None)."""
    if not backbone_id:
        return None
    models_root = Path(settings.ENGINE["MODELS_ROOT"])
    safe_name = backbone_id.replace("/", "__")
    output_dir = models_root / "backbones" / safe_name
    if backbone_is_converted(output_dir):
        return output_dir
    try:
        return convert_backbone(backbone_id, output_dir)
    except Exception as exc:  # noqa: BLE001 — surfaced to the caller as a clear error
        raise BackboneConversionError(f"cannot convert backbone {backbone_id}: {exc}") from exc
