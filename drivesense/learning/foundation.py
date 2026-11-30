"""Shared ViT token contract for local DINOv2/DINOv3 backbones."""

import json
import math
from pathlib import Path

from .data import RGB_MEAN, RGB_STD


POOLING = ("cls", "patch-mean", "roi-patches")
TYPES = {"dinov2": ("dinov2", "dinov2_with_registers"), "dinov3": ("dinov3_vit",)}


def representation_metadata(options):
    if not options or "representation" not in options:
        return {"pooling": "cls", "layers": [], "roi_fraction": .75}
    return options["representation"]


def normalization(spec):
    stored = (spec.foundation_config or {}).get("normalization")
    return (stored["mean"], stored["std"]) if stored else (RGB_MEAN, RGB_STD)


def read_normalization(path):
    source = path / "preprocessor_config.json"
    if not source.is_file():
        return {"mean": RGB_MEAN.tolist(), "std": RGB_STD.tolist()}
    data = json.loads(source.read_text(encoding="utf-8"))
    mean, std = data.get("image_mean"), data.get("image_std")
    if (
        not isinstance(mean, list) or not isinstance(std, list) or len(mean) != 3 or len(std) != 3
        or not all(math.isfinite(x) for x in (*mean, *std)) or any(x <= 0 for x in std)
        or data.get("do_rescale") is False or data.get("do_normalize") is False
        or not math.isclose(data.get("rescale_factor", 1 / 255), 1 / 255, rel_tol=1e-6)
    ):
        raise ValueError("Local DINO processor must declare three RGB means/stds and standard uint8 rescaling")
    return {"mean": mean, "std": std}


def token_layout(height, width, config):
    patch = config.patch_size
    if type(patch) is not int or patch < 1 or height % patch or width % patch:
        raise ValueError(f"DINO ViT requires height and width divisible by patch_size={patch}")
    registers = getattr(config, "num_register_tokens", 0)
    if type(registers) is not int or registers < 0:
        raise ValueError("Invalid DINO register-token count")
    return height // patch, width // patch, 1 + registers


def pool_tokens(tokens, rows, cols, first_patch, pooling, fraction=.75):
    if tokens.ndim != 3 or tokens.shape[1] != first_patch + rows * cols:
        raise ValueError("DINO token count does not match CLS/register/patch layout")
    if pooling == "cls":
        return tokens[:, 0]
    patches = tokens[:, first_patch:]
    if pooling == "patch-mean":
        return patches.mean(axis=1)
    if pooling != "roi-patches":
        raise ValueError(f"Unknown DINO token pooling: {pooling}")
    # Pool a centered spatial region of each target crop, using the true patch grid.
    crop_rows, crop_cols = max(1, round(rows * fraction)), max(1, round(cols * fraction))
    r, c = (rows - crop_rows) // 2, (cols - crop_cols) // 2
    spatial = patches.reshape(tokens.shape[0], rows, cols, tokens.shape[-1])
    return spatial[:, r:r + crop_rows, c:c + crop_cols].mean(axis=(1, 2))


def load_foundation(spec, path: Path | None):
    try:
        from transformers import AutoConfig, AutoModel
    except ImportError as exc:
        raise RuntimeError("Install a Transformers version providing the chosen DINO ViT") from exc

    stored = spec.foundation_config
    representation = representation_metadata(stored)
    pooling, layers, fraction = (representation[key] for key in ("pooling", "layers", "roi_fraction"))
    if pooling not in POOLING or not 0 < fraction <= 1 or not isinstance(layers, list) or len(set(layers)) != len(layers):
        raise ValueError("Invalid DINO representation settings")
    wrapped = stored is not None and "representation" in stored
    architecture = stored.get("model") if wrapped else stored
    expected = TYPES[spec.backbone]
    if architecture is not None:
        model_type = architecture.get("model_type")
        if model_type not in expected:
            raise ValueError(f"Serialized backbone is not the required {expected} model")
        config = AutoConfig.for_model(model_type, **{k: v for k, v in architecture.items() if k != "model_type"})
        backbone = AutoModel.from_config(config)
        means = stored.get("normalization") if wrapped else None
    else:
        if path is None or not path.is_dir():
            raise ValueError(f"{spec.backbone} requires a locally authorized Transformers checkpoint directory")
        config = AutoConfig.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
        if config.model_type not in expected:
            raise ValueError(f"Local backbone {config.model_type} does not match requested {expected}")
        backbone = AutoModel.from_pretrained(str(path), config=config, local_files_only=True, trust_remote_code=False)
        means = read_normalization(path)
    rows, cols, first_patch = token_layout(spec.height, spec.width, config)
    depth = config.num_hidden_layers + 1
    if any(type(layer) is not int or not -depth <= layer < depth for layer in layers):
        raise ValueError(f"DINO fusion layer outside [{-depth}, {depth - 1}]")
    if spec.mode == "partial" and layers and all(layer % depth != depth - 1 for layer in layers):
        raise ValueError("Partial fine-tuning must consume the final trainable transformer block")
    blocks = getattr(backbone, "layer", None)
    if blocks is None:
        blocks = getattr(getattr(backbone, "encoder", None), "layer", None)
    if blocks is None or not len(blocks):
        raise ValueError(f"Cannot identify the last transformer block for {expected}")
    meta = architecture if architecture is not None else json.loads(config.to_json_string(use_diff=False))
    # The legacy DINOv2 checkpoint stored just the HF config. Keep its exact resume identity.
    if wrapped or spec.backbone == "dinov3" or architecture is None and means is not None:
        meta = {"model": meta, "representation": representation, "normalization": means}
    return backbone, config.hidden_size * max(1, len(layers)), blocks[-1], meta


def forward_foundation(torch, backbone, crops, metadata):
    options = representation_metadata(metadata)
    rows, cols, first_patch = token_layout(crops.shape[-2], crops.shape[-1], backbone.config)
    layers = options["layers"]
    output = backbone(pixel_values=crops, output_hidden_states=bool(layers))
    tokens = [output.hidden_states[index] for index in layers] if layers else [output.last_hidden_state]
    pooled = [pool_tokens(x, rows, cols, first_patch, options["pooling"], options["roi_fraction"]) for x in tokens]
    return pooled[0] if len(pooled) == 1 else torch.cat(pooled, dim=-1)
