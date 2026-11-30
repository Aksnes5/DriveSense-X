"""Deterministic training with atomic, resumable epoch checkpoints."""

import os
import random
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..datasets.bdd100k import find_root
from ..datasets.common import atomic_file, digest_file, json_line
from .appearance import AppearanceSpec, build_appearance, load_checkpoint, torch_module
from .data import CropDataset, CrossFrameBatches, read_samples
from .foundation import TYPES, normalization


def seed_training(seed: int, deterministic: bool = False):
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch = torch_module()
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(deterministic)
    return torch


def save_checkpoint(torch, destination: Path, state: dict):
    with atomic_file(destination, binary=True) as handle:
        torch.save(state, handle)


def require_resume_metadata(resume, state, amp):
    if bool(resume["scaler"]) != amp:
        raise ValueError("Resume precision must match the saved AMP training mode")
    for key, value in state.items():
        if resume.get(key) != value:
            raise ValueError(f"Resume checkpoint has different {key} metadata")


def run_epochs(torch, model, config, state, batch_source, objective):
    device = torch.device(config.device)
    if config.epochs < 1 or config.accumulate < 1 or config.lr <= 0:
        raise ValueError("Require positive epochs, accumulation steps and learning rate")
    if config.amp and device.type != "cuda":
        raise ValueError("AMP training requires CUDA")
    if config.memory_fraction is not None:
        if device.type != "cuda" or not 0 < config.memory_fraction <= 1:
            raise ValueError("Memory fraction requires CUDA and a value in (0,1]")
        torch.cuda.set_per_process_memory_fraction(config.memory_fraction, device)
    model.to(device)
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=config.amp)
    start = 0
    if config.resume is not None:
        resume = load_checkpoint(config.resume, state["kind"])
        require_resume_metadata(resume, state, config.amp)
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        scaler.load_state_dict(resume["scaler"])
        start = resume["epoch"]
        if type(start) is not int or not 0 <= start < config.epochs:
            raise ValueError("Target epochs must exceed the completed checkpoint epoch")
    output = config.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    last = output / "last.pt"
    if last.exists() and (config.resume is None or config.resume.resolve() != last):
        raise ValueError(f"Choose a new output directory or resume explicitly from {last}")

    def save(epoch):
        save_checkpoint(torch, last, {
            **state, "epoch": epoch, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
        })

    save(start)
    for epoch in range(start, config.epochs):
        seed_training(config.seed + epoch, config.deterministic)
        model.train()
        batches = batch_source(epoch, device)
        count = len(batches)
        if count == 0:
            raise ValueError("No train batches")
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        try:
            for step, batch in enumerate(batches):
                width = min(config.accumulate, count - (step // config.accumulate) * config.accumulate)
                context = torch.autocast("cuda", dtype=torch.float16) if config.amp else nullcontext()
                with context:
                    loss = objective(model, batch, device)
                if not torch.isfinite(loss).item():
                    raise ValueError(f"Nonfinite training loss at epoch {epoch + 1}, step {step + 1}")
                total += loss.detach().item()
                scaler.scale(loss / width).backward()
                if (step + 1) % config.accumulate == 0 or step + 1 == count:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
        except torch.OutOfMemoryError as exc:
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            recovery = ("Resume with identical controls or start a separately versioned run with a smaller batch."
                        if state["kind"] == "association" else
                        "Reduce the batch size or increase accumulation if the saved protocol permits it.")
            raise RuntimeError(f"Memory exhausted. Checkpoint: {last}. {recovery}") from exc
        save(epoch + 1)
        row = {"epoch": epoch + 1, "loss": total / count, "steps": count}
        effective = getattr(batches, "effective_examples", None)
        if effective:
            row.update(optimizer_groups=len(effective), actual_effective_batch_min=min(effective),
                       actual_effective_batch_max=max(effective))
        with (output / "train.jsonl").open("a", encoding="utf-8") as log:
            log.write(json_line(row) + "\n")
        print(json_line(row), flush=True)
    return last


def metric_losses(features, labels, *, temperature=0.07, margin=0.2):
    torch = torch_module()
    if temperature <= 0 or margin < 0:
        raise ValueError("Temperature must be positive and triplet margin nonnegative")
    if features.ndim != 2 or labels.ndim != 1 or len(features) != len(labels) or features.device != labels.device:
        raise ValueError("Metric loss expects aligned features (N,D) and labels (N,) on the same device")
    similarity = (features.float() @ features.float().T).clamp(-1.0, 1.0)
    diagonal = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    same = labels[:, None] == labels[None, :]
    positive = same & ~diagonal
    negative = ~same
    valid = positive.any(dim=1) & negative.any(dim=1)
    if not valid.any().item():
        raise ValueError("Metric loss requires anchors with both a positive and a negative")
    logits = similarity / temperature
    partition = logits.masked_fill(diagonal, -torch.inf).logsumexp(dim=1)
    positive_logit = logits.masked_fill(~positive, 0).sum(1) / positive.sum(1).clamp_min(1)
    contrastive = (partition - positive_logit)[valid].mean()
    hardest_positive = similarity.masked_fill(~positive, torch.inf).amin(dim=1)
    hardest_negative = similarity.masked_fill(~negative, -torch.inf).amax(dim=1)
    triplet = (margin + hardest_negative[valid] - hardest_positive[valid]).clamp_min(0).mean()
    return contrastive, triplet


def spec_from_args(args):
    if args.height is None and args.width is None and args.backbone == "osnet":
        shape = (256, 128)
    else:
        shape = (args.height or 224, args.width or 224)
    pooling = getattr(args, "pooling", None)
    layers = getattr(args, "fusion_layer", None)
    roi = getattr(args, "roi_fraction", None)
    options = None
    if pooling or layers or roi is not None:
        if args.backbone not in TYPES:
            raise ValueError("Token pooling and layer fusion require a DINO ViT")
        options = {"representation": {"pooling": pooling or "cls", "layers": layers or [],
                                      "roi_fraction": .75 if roi is None else roi}}
    return AppearanceSpec(args.backbone, args.mode, args.embedding_dim, *shape, options)


def initialize_appearance(args):
    spec = spec_from_args(args)
    if spec.mode == "frozen" and args.backbone_path is None:
        raise ValueError("A frozen appearance reference requires explicitly supplied pretrained weights")
    torch = seed_training(args.seed)
    model = build_appearance(spec, args.backbone_path)
    save_checkpoint(torch, args.output, {
        "kind": "appearance", "schema_version": 1,
        "appearance": asdict(model.spec), "model": model.state_dict(), "train_sequences": [],
    })


def train_appearance(args):
    if args.workers < 0 or args.triplet_weight < 0:
        raise ValueError("Workers and triplet weight must be nonnegative")
    torch = seed_training(args.seed, args.deterministic)
    root = find_root(args.root.resolve())
    samples = read_samples(args.index, "train")
    resume = load_checkpoint(args.resume, "appearance") if args.resume else None
    spec = AppearanceSpec(**resume["appearance"]) if resume else spec_from_args(args)
    if spec.mode == "frozen":
        raise ValueError("Use init-appearance for a frozen reference")
    model = build_appearance(spec, None if resume else args.backbone_path)
    dataset = CropDataset(root, samples, spec.height, spec.width, augment=True,
                          normalization=normalization(model.spec))
    sampler = CrossFrameBatches(samples, args.identities_per_batch, args.min_gap, args.max_gap, args.seed)

    def batches(epoch, device):
        sampler.epoch = epoch
        generator = torch.Generator().manual_seed(args.seed + epoch)
        return torch.utils.data.DataLoader(
            dataset, batch_sampler=sampler, num_workers=args.workers,
            generator=generator, pin_memory=device.type == "cuda",
        )

    def objective(net, batch, device):
        images, ids = (value.to(device, non_blocking=True) for value in batch)
        contrastive, triplet = metric_losses(net(images), ids, temperature=args.temperature, margin=args.margin)
        return contrastive + args.triplet_weight * triplet

    return run_epochs(torch, model, args, {
        "kind": "appearance", "schema_version": 1, "appearance": asdict(model.spec),
        "index_sha256": digest_file(args.index)["sha256"], "train_sequences": sorted({sample.sequence for sample in samples}),
        "training_protocol": {
            "seed": args.seed, "min_gap": args.min_gap, "max_gap": args.max_gap,
            "temperature": args.temperature, "margin": args.margin, "triplet_weight": args.triplet_weight,
            "lr": args.lr, "deterministic": args.deterministic,
        },
    }, batches, objective)
