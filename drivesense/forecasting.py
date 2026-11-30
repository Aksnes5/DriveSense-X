"""Short-horizon image-plane baselines and trainable trajectory forecasters."""

import hashlib
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import groupby
from pathlib import Path
from time import perf_counter

import numpy as np

from .core import local_file, read_lines, summarize_latencies
from .datasets.common import atomic_file, digest_file, write_json


@dataclass(frozen=True)
class ForecastSpec:
    method: str = "constant-velocity"
    history: int = 5
    horizon: int = 5
    interval: float = 0.2
    hidden: int = 64

    def __post_init__(self):
        if self.method not in ("constant-velocity", "kalman", "gru", "lstm", "transformer"):
            raise ValueError("Unknown forecast method")
        if self.history < 2 or self.horizon < 1 or not math.isfinite(self.interval) or self.interval <= 0:
            raise ValueError("Forecast history, horizon and seconds per step must be positive")
        if self.hidden < 8 or self.hidden % 4:
            raise ValueError("Forecast hidden dimension must be a multiple of four of at least eight")


def centers(history) -> tuple[np.ndarray, np.ndarray]:
    times = np.asarray([time for time, _ in history], dtype=np.float64)
    xy = np.asarray([[(box[0] + box[2]) / 2, (box[1] + box[3]) / 2] for _, box in history], dtype=np.float64)
    return times, xy


def resample_history(times, xy, spec):
    grid = times[-1] - np.arange(spec.history - 1, -1, -1) * spec.interval
    if grid[0] < times[0] - 1e-6 or np.any(np.diff(times) <= 0):
        return None
    return np.column_stack([np.interp(grid, times, xy[:, dim]) for dim in (0, 1)])


def kalman_velocity(times, positions) -> tuple[np.ndarray, np.ndarray]:
    state = np.r_[positions[0], (positions[1] - positions[0]) / (times[1] - times[0])]
    covariance = np.diag([9.0, 9.0, 100.0, 100.0])
    observe = np.eye(4)[:2]
    unit = np.eye(2)
    for i, dt in enumerate(np.diff(times), start=1):
        transition = np.eye(4)
        transition[:2, 2:] = unit * dt
        acceleration = np.vstack((unit * (dt * dt / 2), unit * dt))
        state = transition @ state
        covariance = transition @ covariance @ transition.T + 25 * acceleration @ acceleration.T
        innovation = positions[i] - observe @ state
        gain = np.linalg.solve(observe @ covariance @ observe.T + unit * 4, observe @ covariance).T
        state += gain @ innovation
        covariance = (np.eye(4) - gain @ observe) @ covariance
    return state[:2], state[2:]


def torch_backend():
    try:
        import torch
    except ImportError as exc:
        raise ValueError("Install PyTorch for learned forecasting") from exc
    return torch


def build_model(torch, spec: ForecastSpec):
    nn = torch.nn
    recurrent = {"gru": nn.GRU, "lstm": nn.LSTM}.get(spec.method)

    class ForecastModel(nn.Module):
        def __init__(self):
            super().__init__()
            if recurrent:
                self.encoder = recurrent(2, spec.hidden, batch_first=True)
            else:
                self.project = nn.Linear(2, spec.hidden)
                self.position = nn.Parameter(torch.zeros(1, spec.history, spec.hidden))
                self.encoder = nn.TransformerEncoder(
                    nn.TransformerEncoderLayer(spec.hidden, 4, spec.hidden * 2, dropout=0.1, batch_first=True), 2,
                )
            self.output = nn.Linear(spec.hidden, spec.horizon * 2)

        def forward(self, seq):
            if recurrent:
                values, _ = self.encoder(seq)
            else:
                values = self.encoder(self.project(seq) + self.position)
            return self.output(values[:, -1]).reshape(-1, spec.horizon, 2)

    return ForecastModel()


def forecast_path(spec: ForecastSpec, model=None, device="cpu"):
    torch = torch_backend() if model is not None else None

    def predict(history):
        if len(history) < 2:
            return []
        times, positions = centers(history)
        if not np.isfinite(times).all() or not np.isfinite(positions).all() or (np.diff(times) <= 0).any():
            return []
        increments = np.arange(1, spec.horizon + 1)[:, None] * spec.interval
        if spec.method == "constant-velocity":
            span = min(len(times), spec.history)
            initial = positions[-1]
            velocity = (initial - positions[-span]) / (times[-1] - times[-span])
            prediction = initial + increments * velocity
        elif spec.method == "kalman":
            initial, velocity = kalman_velocity(times[-spec.history:], positions[-spec.history:])
            prediction = initial + increments * velocity
        else:
            available = resample_history(times, positions, spec)
            if available is None:
                return []
            normalized = (available - available[-1]) / 128.0
            with torch.inference_mode():
                batch = torch.as_tensor(normalized, device=device, dtype=torch.float32)[None]
                prediction = model(batch)[0].cpu().numpy() * 128.0 + available[-1]
        return prediction.tolist()

    return predict


def build_forecaster(values: dict, device: str = "cpu"):
    if not values:
        return None
    values = dict(values)
    checkpoint = values.pop("checkpoint", None)
    if checkpoint:
        if values:
            raise ValueError("Learned forecast settings are stored in the checkpoint")
        torch = torch_backend()
        stored = torch.load(local_file(checkpoint, "forecast checkpoint"), map_location="cpu", weights_only=True)
        if stored.get("format") != 1:
            raise ValueError("Unsupported forecasting checkpoint")
        spec = ForecastSpec(**stored["spec"])
        model = build_model(torch, spec).to(device)
        model.load_state_dict(stored["model"])
        return forecast_path(spec, model.eval(), device)
    spec = ForecastSpec(**values)
    if spec.method in ("gru", "lstm", "transformer"):
        raise ValueError("Provide a forecasting checkpoint for the requested learned model")
    return forecast_path(spec)


def windows(index: Path, split: str, spec: ForecastSpec, stride: int):
    """Use per-sequence windows with uniform time samples and no split mixing."""
    if stride < 1:
        raise ValueError("Forecast sample stride must be positive")

    def sequence(row):
        if row["split"] != split:
            raise ValueError(f"Expected {split} rows in {index}; got {row['split']}")
        return tuple(row["identity"])[0]

    seen = set()
    for name, frames in groupby(read_lines(index), key=sequence):
        if name in seen:
            raise ValueError(f"Sequence {name} occurs in disjoint runs")
        seen.add(name)
        trajectories = defaultdict(list)
        for row in frames:
            trajectories[tuple(row["identity"])].append((row["time_seconds"], row["bbox_xyxy"]))
        for trajectory in trajectories.values():
            trajectory.sort(key=lambda item: item[0])
            for last in range(spec.history - 1, len(trajectory) - spec.horizon, stride):
                span = trajectory[last - spec.history + 1:last + spec.horizon + 1]
                times, xy = centers(span)
                if not np.allclose(np.diff(times), spec.interval, atol=1e-6):
                    continue
                yield span[:spec.history], xy[spec.history:]


def train_forecaster(args) -> dict:
    torch = torch_backend()
    spec = ForecastSpec(args.method, args.history, args.horizon, args.interval, args.hidden)
    index = local_file(args.index, "training forecast index")
    source_hash = digest_file(index)["sha256"]
    if args.amp and not args.device.startswith("cuda"):
        raise ValueError("Forecast AMP requires CUDA")
    if args.epochs < 1 or args.batch < 1 or args.accumulate < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Forecast epochs, batch size, accumulation and learning rate must be positive")
    last = (args.output / "last.pt").resolve()
    if last.exists() and (not args.resume or args.resume.resolve() != last):
        raise ValueError(f"Choose a new output directory or resume explicitly from {last}")
    protocol = {"seed": args.seed, "sample_stride": args.sample_stride, "lr": args.lr, "amp": args.amp}
    torch.manual_seed(args.seed)
    model = build_model(torch, spec).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    amp = args.amp and args.device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start_epoch = 0
    if args.resume:
        state = torch.load(local_file(args.resume, "resume checkpoint"), map_location=args.device, weights_only=True)
        if (state.get("format"), state.get("spec"), state.get("index_sha256")) != (1, asdict(spec), source_hash):
            raise ValueError("Forecast checkpoint and training data/model settings disagree")
        if state.get("training_protocol") != protocol:
            raise ValueError("Forecast checkpoint does not match seed, sampling, learning rate or precision")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"]
    if start_epoch >= args.epochs:
        raise ValueError("Forecast epochs must exceed the checkpoint epoch")

    inputs, outputs = [], []
    for past, future in windows(index, "train", spec, args.sample_stride):
        _, xy = centers(past)
        inputs.append((xy - xy[-1]) / 128.0)
        outputs.append((future - xy[-1]) / 128.0)
    if not inputs:
        raise ValueError("No contiguous forecasting examples in the training index")
    dataset = torch.utils.data.TensorDataset(
        torch.as_tensor(np.stack(inputs), dtype=torch.float32), torch.as_tensor(np.stack(outputs), dtype=torch.float32),
    )
    try:
        for epoch in range(start_epoch, args.epochs):
            shuffle = torch.Generator().manual_seed(args.seed + epoch)
            torch.manual_seed(args.seed + epoch)
            loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch, shuffle=True, generator=shuffle)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            total = 0.0
            for step, (history, future) in enumerate(loader):
                group = min(args.accumulate, len(loader) - (step // args.accumulate) * args.accumulate)
                with torch.autocast("cuda", enabled=amp):
                    loss = torch.nn.functional.smooth_l1_loss(model(history.to(args.device)), future.to(args.device))
                if not torch.isfinite(loss).item():
                    raise ValueError(f"Nonfinite forecast loss at epoch {epoch + 1}, step {step + 1}")
                scaler.scale(loss / group).backward()
                if (step + 1) % args.accumulate == 0 or step + 1 == len(loader):
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                total += float(loss.detach()) * len(history)
            with atomic_file(last, binary=True) as handle:
                torch.save({
                    "format": 1, "spec": asdict(spec), "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch + 1, "index_sha256": source_hash,
                    "training_protocol": protocol,
                }, handle)
            write_json(args.output / "status.json", {
                "state": "complete" if epoch + 1 == args.epochs else "running",
                "epoch": epoch + 1, "loss": total / len(dataset), "examples": len(dataset),
            })
    except torch.OutOfMemoryError:
        write_json(args.output / "status.json", {"state": "cuda_oom", "recoverable_checkpoint": last.is_file()})
        raise
    return {"checkpoint": str(last), "epochs": args.epochs, "examples": len(dataset)}


def evaluate_forecast(args) -> dict:
    if args.checkpoint:
        torch = torch_backend()
        stored = torch.load(local_file(args.checkpoint, "forecast checkpoint"), map_location="cpu", weights_only=True)
        spec = ForecastSpec(**stored["spec"])
        predict = build_forecaster({"checkpoint": str(args.checkpoint)}, args.device)
    else:
        spec = ForecastSpec(args.method, args.history, args.horizon, args.interval, args.hidden)
        predict = build_forecaster(asdict(spec))
    ade, fde, latency = [], [], []
    total = 0
    for past, future in windows(args.index, "val", spec, args.sample_stride):
        total += 1
        started = perf_counter()
        xy = predict(past)
        latency.append((perf_counter() - started) * 1000)
        if not xy:
            continue
        distance = np.linalg.norm(np.asarray(xy) - future, axis=1)
        ade.append(float(np.mean(distance)))
        fde.append(float(distance[-1]))
    if total == 0:
        raise ValueError("No eligible contiguous validation trajectories")
    result = {
        "spec": asdict(spec), "coordinate_space": "image pixels", "windows": total,
        "coverage": len(ade) / total, "ADE": float(np.mean(ade)) if ade else None,
        "FDE": float(np.mean(fde)) if fde else None, "latency": summarize_latencies(latency),
        "index_sha256": digest_file(args.index)["sha256"],
    }
    write_json(args.output, result)
    return result
