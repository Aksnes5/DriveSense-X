"""Export appearance models and load the exact crop contract in ONNX Runtime."""

import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from .core import local_file
from .datasets.common import digest_file, read_json, write_json
from .learning.data import crop_box, preprocess
from .learning.foundation import normalization


def export_appearance(args) -> dict:
    import onnx
    from .learning.appearance import load_appearance_encoder, torch_module

    torch = torch_module()
    weights = local_file(args.weights, "appearance checkpoint")
    output = args.output.resolve()
    if output.suffix != ".onnx" or output.exists() or output.with_suffix(".onnx.json").exists():
        raise ValueError("Choose a new .onnx appearance output")
    encoder = load_appearance_encoder(weights, device=args.device, precision=args.precision)
    height, width = encoder.spec.height, encoder.spec.width
    sample = torch.zeros((1, 3, height, width), dtype=next(encoder.model.parameters()).dtype, device=args.device)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".drivesense-onnx-") as directory:
        staged = Path(directory) / "appearance.onnx"
        with torch.inference_mode():
            torch.onnx.export(
                encoder.model, sample, str(staged), opset_version=17, dynamo=False,
                input_names=["crops"], output_names=["embeddings"],
                dynamic_axes={"crops": {0: "batch"}, "embeddings": {0: "batch"}},
            )
        onnx.checker.check_model(str(staged))
        staged.replace(output)
    result = {
        "schema_version": 1, "type": "appearance_onnx", "height": height, "width": width,
        "embedding_dim": encoder.model.dimension, "precision": args.precision, "output": str(output),
        "appearance_provenance": encoder.provenance,
        "normalization": [np.asarray(values).tolist() for values in normalization(encoder.spec)],
        "checkpoint_sha256": digest_file(weights)["sha256"], "artifact_sha256": digest_file(output)["sha256"],
    }
    write_json(output.with_suffix(".onnx.json"), result)
    return result


class ONNXAppearance:
    def __init__(self, artifact, *, device="cpu", precision="fp32", batch_size=64):
        import onnxruntime as ort

        self.forward_calls = 0

        artifact = local_file(artifact, "ONNX appearance encoder")
        spec = read_json(artifact.with_suffix(".onnx.json"))
        if spec.get("type") != "appearance_onnx" or spec.get("schema_version") != 1 or spec.get("precision") != precision:
            raise ValueError("ONNX appearance metadata or requested precision does not match")
        if digest_file(artifact)["sha256"] != spec["artifact_sha256"]:
            raise ValueError("ONNX appearance artifact digest mismatch")
        dtype = np.float16 if precision == "fp16" else np.float32
        if device == "cpu":
            if dtype != np.float32:
                raise ValueError("FP16 ONNX appearance requires CUDA")
            providers = ["CPUExecutionProvider"]
            requested = providers[0]
        elif re.fullmatch(r"cuda(?::[0-9]+)?", device):
            import torch

            if not torch.cuda.is_available():
                raise ValueError("CUDA is unavailable")
            requested = "CUDAExecutionProvider"
            providers = [(requested, {"device_id": int(device.split(":")[1]) if ":" in device else 0})]
        else:
            raise ValueError("Use CPU or a CUDA device")
        self.session = ort.InferenceSession(str(artifact), providers=providers)
        if requested not in self.session.get_providers():
            raise ValueError(f"ONNX Runtime did not load {requested}")
        self.session.disable_fallback()
        if batch_size < 1:
            raise ValueError("ONNX appearance batch size must be positive")
        self.height = int(spec["height"])
        self.width = int(spec["width"])
        self.dimension = int(spec["embedding_dim"])
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        expected_type = "tensor(float16)" if dtype == np.float16 else "tensor(float)"
        if (
            len(inputs) != 1 or inputs[0].name != "crops" or inputs[0].type != expected_type
            or inputs[0].shape[1:] != [3, self.height, self.width] or isinstance(inputs[0].shape[0], int)
            or len(outputs) != 1 or outputs[0].name != "embeddings" or outputs[0].type != "tensor(float)"
            or len(outputs[0].shape) != 2
            or isinstance(outputs[0].shape[1], int) and outputs[0].shape[1] != self.dimension
        ):
            raise ValueError("ONNX graph input/output names, dtypes or shapes do not match the appearance contract")
        self.provenance = spec.get("appearance_provenance", {})
        self.normalization = spec.get("normalization")
        if self.normalization is not None:
            stats = np.asarray(self.normalization, dtype=np.float32)
            if stats.shape != (2, 3) or not np.isfinite(stats).all() or (stats[1] <= 0).any():
                raise ValueError("Invalid appearance ONNX normalization")
        self.dtype = dtype
        self.batch_size = batch_size

    def __call__(self, frame_rgb, boxes) -> np.ndarray:
        if len(boxes) == 0:
            return np.empty((0, self.dimension), dtype=np.float32)
        image = Image.fromarray(frame_rgb)
        width, height = image.size
        output = []
        for start in range(0, len(boxes), self.batch_size):
            crops = [
                preprocess(image.crop(crop_box(getattr(item, "bbox", item), width, height)), self.height, self.width,
                           normalization=self.normalization)
                for item in boxes[start:start + self.batch_size]
            ]
            result, = self.session.run(["embeddings"], {"crops": np.asarray(crops, dtype=self.dtype)})
            self.forward_calls += 1
            if result.shape != (len(crops), self.dimension) or not np.isfinite(result).all():
                raise ValueError("Invalid shape or values from ONNX appearance encoding")
            output.append(result.astype(np.float32, copy=False))
        return np.concatenate(output)
