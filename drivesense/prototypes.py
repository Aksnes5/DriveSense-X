"""Server-only probes for RF-DETR spatial feature reuse and SAM 2 box propagation."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from .core import DetectorConfig, Frame, local_file
from .datasets.common import digest_file, file_name, write_json
from .detectors import selected_device
from .evaluation import recorded_results
from .rf_detr import RFDETRDetector, VARIANTS


def feature_boxes(boxes, source_shape, grid_shape):
    height, width = source_shape
    rows, cols = grid_shape
    if min(height, width, rows, cols) < 1:
        raise ValueError("Feature maps require nonempty source and grid dimensions")
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4) * [cols / width, rows / height, cols / width, rows / height]


def shared(args):
    import torch
    from torchvision.ops import roi_align

    image, weights = local_file(args.image, "shared probe image"), local_file(args.weights, "RF-DETR checkpoint")
    resolution = VARIANTS[args.variant]
    config = DetectorConfig(kind="rfdetr", rf_variant=args.variant, class_space=args.class_space, resolution=resolution)
    detector = RFDETRDetector(config, weights, args.device, "fp32")
    with Image.open(image) as source:
        frame = Frame("shared-probe", 0, image.name, 0., np.asarray(source.convert("RGB")).copy())
    features = []
    backbone = detector.model.model.model.backbone

    def capture(_module, _inputs, outputs):
        maps, _, _ = outputs
        features.append(maps[0].tensors.detach())

    hook = backbone.register_forward_hook(capture)
    try:
        detections, = detector.predict([frame], resolution)
    finally:
        hook.remove()
    if len(features) != 1 or not detections:
        raise ValueError("The probe requires exactly one native backbone pass and at least one detection")
    fmap = features[0].float()
    boxes = feature_boxes([d.bbox for d in detections], frame.image.shape[:2], fmap.shape[-2:])
    with torch.inference_mode():
        coordinates = torch.as_tensor(boxes, dtype=fmap.dtype, device=fmap.device)
        pooled = roi_align(fmap, [coordinates], (3, 3), aligned=True).mean(dim=(-1, -2))
    if not torch.isfinite(pooled).all().item():
        raise ValueError("Shared feature probe returned non-finite values")
    return {"status": "technical-prototype", "backbone_calls": len(features), "detections": len(detections),
            "spatial_map": list(fmap.shape), "feature_shape": list(pooled.shape),
            "weights_sha256": digest_file(weights)["sha256"], "image_sha256": digest_file(image)["sha256"]}


def mask_box(mask):
    y, x = np.nonzero(np.asarray(mask))
    return None if len(x) == 0 else [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]


def sam2_clip(args):
    import torch
    from sam2.build_sam import build_sam2_video_predictor

    weights = local_file(args.weights, "SAM 2 checkpoint")
    if not 2 <= args.max_frames <= 120 or not 1 <= args.max_objects <= 16:
        raise ValueError("Use a clip of 2–120 frames and up to 16 initial objects")
    file_name(args.sequence, "prediction sequence")
    receipt, stream = recorded_results(args.predictions, "tracks")
    rows = []
    for row in stream:
        if row["frame"]["sequence"] == args.sequence:
            rows.append(row)
            if len(rows) == args.max_frames:
                break
    if len(rows) < 2 or [r["frame"]["index"] for r in rows] != list(range(len(rows))):
        raise ValueError("Provide a native-stride conterminous prediction clip starting at frame zero")
    seeds = sorted(rows[0]["tracks"], key=lambda item: -item["confidence"])[:args.max_objects]
    if not seeds:
        raise ValueError("The initial frame must have at least one predicted track box")
    classes = {int(row["track_id"]): row["class_id"] for row in seeds}
    source = (args.frames / args.sequence).resolve()
    results = []
    with TemporaryDirectory(prefix="drivesense-sam2-") as directory:
        for index, row in enumerate(rows):
            path = local_file(source / file_name(row["frame"]["name"], "prediction frame"), "clip frame")
            if path.parent != source or path.suffix.lower() not in (".jpg", ".jpeg"):
                raise ValueError("SAM 2 video directories require local JPEG frames")
            target = Path(directory) / f"{index:06d}.jpg"
            try:
                os.link(path, target)
            except OSError:
                target.symlink_to(path)
        with torch.inference_mode():
            device = selected_device(args.device)
            predictor = build_sam2_video_predictor(args.config, str(weights), device=device,
                                                    apply_postprocessing=False)
            state = predictor.init_state(video_path=directory, offload_video_to_cpu=True, offload_state_to_cpu=True)
            for item in seeds:
                predictor.add_new_points_or_box(
                    state, frame_idx=0, obj_id=int(item["track_id"]), box=np.asarray(item["bbox"], dtype=np.float32),
                )
            for index, ids, masks in predictor.propagate_in_video(state, start_frame_idx=0):
                objects = []
                for obj_id, mask in zip(ids, masks, strict=True):
                    binary = (mask[0] > 0).cpu().numpy()
                    if binary.shape != (rows[index]["frame"]["height"], rows[index]["frame"]["width"]):
                        raise ValueError("SAM 2 mask does not match the input frame dimensions")
                    box = mask_box(binary)
                    if box is not None:
                        objects.append({"track_id": int(obj_id), "class_id": classes[int(obj_id)],
                                        "bbox": box, "mask_pixels": int(binary.sum())})
                results.append({"frame": rows[index]["frame"], "objects": objects})
    if len(results) != len(rows) or not any(frame["objects"] for frame in results):
        raise ValueError("SAM 2 must propagate every selected frame and produce a nonempty mask")
    return {"status": "technical-prototype", "source": args.sequence, "seed_frame": 0, "prompts": len(seeds),
            "model_config": args.config, "weights_sha256": digest_file(weights)["sha256"],
            "prompt_run_sha256": digest_file(args.predictions)["sha256"], "prompt_profile": receipt["manifest"]["run_profile"],
            "frames": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    probe = commands.add_parser("shared")
    probe.set_defaults(handler=shared)
    probe.add_argument("--image", type=Path, required=True)
    probe.add_argument("--variant", choices=VARIANTS, default="small")
    probe.add_argument("--class-space", choices=("coco", "bdd"), default="coco")
    masks = commands.add_parser("sam2")
    masks.set_defaults(handler=sam2_clip)
    masks.add_argument("--config", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    masks.add_argument("--predictions", type=Path, required=True)
    masks.add_argument("--frames", type=Path, required=True)
    masks.add_argument("--sequence", required=True)
    masks.add_argument("--max-frames", type=int, default=60)
    masks.add_argument("--max-objects", type=int, default=8)
    for command in (probe, masks):
        command.add_argument("--weights", type=Path, required=True)
        command.add_argument("--device", default="cuda:0")
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute or args.output.exists():
        parser.error("Pass --execute on the authorized validation host and choose a new output")
    result = args.handler(args)
    write_json(args.output, result)
    print(json.dumps({key: value for key, value in result.items() if key != "frames"}, indent=2))


if __name__ == "__main__":
    main()
