"""Local-only appearance backbones, checkpoint loading and crop inference."""

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .data import crop_box, preprocess
from .foundation import TYPES, forward_foundation, load_foundation, normalization, representation_metadata


BACKBONES = ("resnet", "osnet", "vit", "dinov2", "dinov3", "qd-crop")
MODES = ("full", "frozen", "projection", "partial", "adapter")


@dataclass(frozen=True)
class AppearanceSpec:
    backbone: str = "qd-crop"
    mode: str = "full"
    embedding_dim: int = 256
    height: int = 224
    width: int = 224
    foundation_config: dict | None = None

    def __post_init__(self):
        if self.backbone not in BACKBONES or self.mode not in MODES:
            raise ValueError("Unknown appearance backbone or fine-tuning mode")
        if self.embedding_dim < 2 or min(self.height, self.width) < 16:
            raise ValueError("Embedding dimension must be >=2 with crop dimensions >=16")
        if self.backbone == "vit" and (self.height != self.width or self.height % 16):
            raise ValueError("Torchvision ViT requires a square image size divisible by 16")


def torch_module():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install PyTorch in the DriveSense-X training environment") from exc
    return torch


def input_state(torch, path: Path) -> dict:
    if not path.is_file():
        raise ValueError(f"Backbone state dictionary does not exist: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError("Expected a local backbone state dictionary")
    return {key.removeprefix("module."): value for key, value in state.items()}


def make_backbone(torch, spec: AppearanceSpec, path: Path | None):
    nn = torch.nn
    if spec.backbone in TYPES:
        return load_foundation(spec, path)

    if spec.backbone == "osnet":
        try:
            from torchreid import models
        except ImportError as exc:
            raise RuntimeError(f"OSNet requires torchreid and its runtime dependencies: {exc}") from exc
        backbone = models.osnet_x1_0(num_classes=1, pretrained=False)
        if path is not None:
            state = {key: value for key, value in input_state(torch, path).items() if not key.startswith("classifier.")}
            missing, unexpected = backbone.load_state_dict(state, strict=False)
            if unexpected or any(not key.startswith("classifier.") for key in missing):
                raise ValueError(f"Incompatible OSNet backbone. Missing: {missing}, extra: {unexpected}")
        # The softmax path returns its classifier output in training mode.
        backbone.classifier = nn.Identity()
        return backbone, backbone.feature_dim, backbone.conv4, None

    try:
        from torchvision.models import resnet50, vit_b_16
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError("Install torchvision matching the installed PyTorch version") from exc
    if spec.backbone == "vit":
        backbone = vit_b_16(weights=None, image_size=spec.height)
        if path is not None:
            backbone.load_state_dict(input_state(torch, path))
        backbone.heads = nn.Identity()
        return backbone, backbone.hidden_dim, backbone.encoder.layers[-1], None
    backbone = resnet50(weights=None)
    if path is not None:
        backbone.load_state_dict(input_state(torch, path))
    dimension = backbone.fc.in_features
    backbone.fc = nn.Identity()
    return backbone, dimension, backbone.layer4, None


def build_appearance(spec: AppearanceSpec, backbone_path: Path | None = None):
    torch = torch_module()
    nn = torch.nn
    backbone, dimension, last_block, foundation = make_backbone(torch, spec, backbone_path)

    class AppearanceModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.dimension = dimension if spec.mode == "frozen" else spec.embedding_dim
            self.spec = AppearanceSpec(
                spec.backbone, spec.mode, spec.embedding_dim, spec.height, spec.width, foundation,
            )
            self.adapter = (
                nn.Sequential(nn.LayerNorm(dimension), nn.Linear(dimension, 128), nn.GELU(), nn.Linear(128, dimension))
                if spec.mode == "adapter" else None
            )
            if spec.mode == "frozen":
                self.projection = nn.Identity()
            elif spec.backbone == "qd-crop":
                self.projection = nn.Sequential(
                    nn.LayerNorm(dimension), nn.Linear(dimension, dimension // 2), nn.GELU(),
                    nn.Linear(dimension // 2, spec.embedding_dim),
                )
            else:
                self.projection = nn.Sequential(nn.LayerNorm(dimension), nn.Linear(dimension, spec.embedding_dim))
            if spec.mode != "full":
                self.backbone.requires_grad_(False)
            if spec.mode == "partial":
                last_block.requires_grad_(True)

        def train(self, mode=True):
            super().train(mode)
            if spec.mode != "full":
                self.backbone.eval()
            if spec.mode == "partial" and mode:
                last_block.train()
            return self

        def forward(self, crops):
            if spec.backbone in TYPES:
                features = forward_foundation(torch, self.backbone, crops, self.spec.foundation_config)
            else:
                features = self.backbone(crops)
            if self.adapter is not None:
                features = features + self.adapter(features)
            return nn.functional.normalize(self.projection(features).float(), dim=1)

    return AppearanceModel()


def load_checkpoint(checkpoint: Path, expected: str):
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise ValueError(f"Missing checkpoint: {checkpoint}")
    state = torch_module().load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("kind") != expected or state.get("schema_version") != 1:
        raise ValueError(f"Expected a DriveSense-X {expected} checkpoint, schema version 1")
    return state


class AppearanceEncoder:
    """Adapt RGB frames and xyxy boxes to batched, unit-normalized embeddings."""

    def __init__(self, model, device, precision: str, *, batch_size: int = 64):
        self.forward_calls = 0
        torch = torch_module()
        self.device = torch.device(device)
        if precision not in ("fp32", "fp16", "amp") or (precision != "fp32" and self.device.type != "cuda"):
            raise ValueError("FP16 and AMP inference require a CUDA device")
        if batch_size < 1:
            raise ValueError("Encoder batch size must be positive")
        self.precision = precision
        self.batch_size = batch_size
        self.model = model.to(self.device).eval()
        if precision == "fp16":
            self.model.half()
        self.spec = model.spec

    def crop_inputs(self, frame_rgb, boxes) -> np.ndarray:
        if not isinstance(frame_rgb, np.ndarray) or frame_rgb.dtype != np.uint8:
            raise ValueError("Expected a uint8 HWC RGB frame")
        if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
            raise ValueError("Expected a uint8 HWC RGB frame")
        height, width = frame_rgb.shape[:2]
        frame = Image.fromarray(frame_rgb)
        crops = []
        for detection in boxes:
            box = crop_box(getattr(detection, "bbox", detection), width, height)
            crops.append(preprocess(frame.crop(box), self.spec.height, self.spec.width, normalization=normalization(self.spec)))
        if not crops:
            return np.empty((0, 3, self.spec.height, self.spec.width), dtype=np.float32)
        return np.stack(crops)

    def tensor_inputs(self, frame_rgb, boxes):
        return self._to_device(torch_module(), self.crop_inputs(frame_rgb, boxes))

    def _to_device(self, torch, pixels):
        dtype = torch.float16 if self.precision == "fp16" else torch.float32
        return torch.from_numpy(pixels).to(self.device, dtype=dtype)

    @staticmethod
    def _to_host(features):
        return features.float().cpu().numpy()

    def __call__(self, frame_rgb, boxes) -> np.ndarray:
        return self._encode(frame_rgb, boxes)

    def encode_phases(self, frame_rgb, boxes, phase) -> np.ndarray:
        """Run the same encoder path with an explicit profiler around each phase."""
        return self._encode(frame_rgb, boxes, phase=phase)

    def _encode(self, frame_rgb, boxes, *, phase=None) -> np.ndarray:
        torch = torch_module()
        boxes = list(boxes)
        if not boxes:
            return np.empty((0, self.model.dimension), dtype=np.float32)
        result = []
        with torch.inference_mode():
            for offset in range(0, len(boxes), self.batch_size):
                batch = boxes[offset:offset + self.batch_size]
                if phase is None:
                    tensor = self.tensor_inputs(frame_rgb, batch)
                else:
                    pixels = phase("preprocess_ms", self.crop_inputs, frame_rgb, batch)
                    tensor = phase("transfer_ms", self._to_device, torch, pixels)
                precision = torch.autocast("cuda", dtype=torch.float16) if self.precision == "amp" else nullcontext()
                with precision:
                    features = self.model(tensor) if phase is None else phase("forward_ms", self.model, tensor)
                self.forward_calls += 1
                result.append(self._to_host(features) if phase is None else phase("output_ms", self._to_host, features))
        return np.concatenate(result) if phase is None else phase("output_ms", np.concatenate, result)

    encode = __call__


def load_appearance_encoder(checkpoint, device="cpu", precision="fp32", backbone_path=None, *, batch_size=64):
    state = load_checkpoint(Path(checkpoint), "appearance")
    path = None if backbone_path is None else Path(backbone_path)
    model = build_appearance(AppearanceSpec(**state["appearance"]), path)
    model.load_state_dict(state["model"])
    encoder = AppearanceEncoder(model, device, precision, batch_size=batch_size)
    encoder.provenance = {
        "backbone": model.spec.backbone, "mode": model.spec.mode, "epoch": state.get("epoch", 0),
        "train_sequences": state.get("train_sequences", []),
        "frozen_pretrained": model.spec.mode == "frozen" and not state.get("train_sequences"),
        "representation": representation_metadata(model.spec.foundation_config) if model.spec.backbone in TYPES else None,
    }
    return encoder
