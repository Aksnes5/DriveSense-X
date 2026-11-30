"""Local video and image decoding, bounded prefetch and controlled perturbations."""

import hashlib
import math
import queue
import re
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Thread

import numpy as np

from .core import Frame
from .datasets.acquisition import IMAGE_SUFFIXES


def opencv():
    try:
        import cv2
    except ImportError as exc:
        raise ValueError("Install OpenCV for video, camera motion or rendered output") from exc
    return cv2


def natural_key(path: Path) -> tuple:
    return tuple((0, int(part)) if part.isdecimal() else (1, part.casefold())
                 for part in re.split(r"(\d+)", path.name))


def image_frames(directory: Path, fps: float, stride: int, before_decode=None):
    from PIL import Image

    images = sorted(
        (path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
        key=natural_key,
    )
    if not images:
        raise ValueError(f"No images found in {directory}")
    for index in range(0, len(images), stride):
        path = images[index]
        if before_decode is not None:
            before_decode()
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
        yield Frame(directory.name, index, path.name, index / fps, rgb)


def video_frames(source: Path | int, fps: float | None, stride: int):
    cv2 = opencv()
    capture = cv2.VideoCapture(source if isinstance(source, int) else str(source))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Cannot open video source {source}")
    source_fps = fps if fps is not None else capture.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(source_fps) or source_fps <= 0:
        capture.release()
        raise ValueError(f"Specify FPS for video source {source}")
    sequence = f"camera-{source}" if isinstance(source, int) else source.stem
    try:
        index = 0
        while True:
            ok, image = capture.read()
            if not ok:
                break
            if index % stride == 0:
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                yield Frame(sequence, index, f"{index:08d}.jpg", index / source_fps, rgb)
            index += 1
    finally:
        capture.release()


def source_frames(source: str, kind: str, *, fps=None, stride=1, selected_sequences=None, before_decode=None):
    if kind == "camera":
        yield from video_frames(int(source), fps, stride)
        return
    path = Path(source).expanduser().resolve()
    if kind == "video":
        if not path.is_file():
            raise ValueError(f"Missing local video: {path}")
        yield from video_frames(path, fps, stride)
        return
    if not path.is_dir():
        raise ValueError(f"Missing local image directory: {path}")
    if kind == "sequence":
        yield from image_frames(path, fps or 30.0, stride, before_decode)
        return
    sequences = [folder for folder in sorted(path.iterdir(), key=natural_key)
                 if folder.is_dir() and not folder.name.startswith(".")]
    if not sequences:
        raise ValueError(f"No sequences in {path}")
    for directory in sequences:
        if selected_sequences is None or directory.name in selected_sequences:
            yield from image_frames(directory, fps or 5.0, stride, before_decode)


@dataclass(frozen=True)
class PerturbedSource:
    blur_radius: float = 0.0
    jpeg_quality: int | None = None
    downsample: float = 1.0
    noise_sigma: float = 0.0
    brightness: float = 1.0

    def __post_init__(self):
        for value in (self.blur_radius, self.noise_sigma, self.brightness, self.downsample):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Perturbation values must be finite and nonnegative")
        if not 0 < self.downsample <= 1 or (
            self.jpeg_quality is not None and not 1 <= self.jpeg_quality <= 100
        ):
            raise ValueError("Downsample scale must be in (0,1] and JPEG quality in [1,100]")

    def apply(self, frame: Frame, seed: int) -> Frame:
        if self == PerturbedSource():
            return frame
        from io import BytesIO

        from PIL import Image, ImageEnhance, ImageFilter

        image = Image.fromarray(frame.image)
        if self.downsample < 1:
            size = tuple(max(1, round(value * self.downsample)) for value in image.size)
            image = image.resize(size, Image.Resampling.BILINEAR).resize(image.size, Image.Resampling.BILINEAR)
        if self.blur_radius:
            image = image.filter(ImageFilter.GaussianBlur(self.blur_radius))
        if self.brightness != 1:
            image = ImageEnhance.Brightness(image).enhance(self.brightness)
        if self.noise_sigma:
            key = f"{seed}:{frame.sequence}:{frame.index}".encode()
            generator = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
            noise = generator.normal(0, self.noise_sigma, frame.image.shape)
            image = Image.fromarray(np.clip(np.asarray(image) + noise, 0, 255).astype(np.uint8))
        if self.jpeg_quality is not None:
            with BytesIO() as buffer:
                image.save(buffer, format="JPEG", quality=self.jpeg_quality)
                buffer.seek(0)
                with Image.open(buffer) as decoded:
                    image = decoded.convert("RGB")
        return Frame(frame.sequence, frame.index, frame.name, frame.timestamp, np.asarray(image))


def prefetch(iterable, limit: int):
    """Yield in source order, propagating decode errors and cancelling on early exit."""
    if limit == 0:
        yield from iterable
        return
    buffered = queue.Queue(maxsize=limit)
    stopped = Event()
    sentinel = object()

    def put(item):
        while not stopped.is_set():
            try:
                buffered.put(item, timeout=0.05)
                return
            except queue.Full:
                continue

    def producer():
        try:
            for item in iterable:
                if stopped.is_set():
                    break
                put(item)
        except Exception as exc:
            put(exc)
        finally:
            close = getattr(iterable, "close", None)
            if close is not None:
                close()
            put(sentinel)

    worker = Thread(target=producer, name="drivesense-decode", daemon=True)
    worker.start()
    try:
        while True:
            item = buffered.get()
            if item is sentinel:
                return
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        stopped.set()
        worker.join(timeout=1)
