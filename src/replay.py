"""Export a local run's numbered JPEGs. Rebuild with python src/replay.py RUN_DIR."""
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

FPS = 5
# Use the bundled FFmpeg writer first. Native MJPEG also works without FFmpeg.
_FORMATS = (("avc1", "mp4", cv2.CAP_FFMPEG),
            ("mp4v", "mp4", cv2.CAP_ANY),
            ("MJPG", "avi", cv2.CAP_ANY))


def _read(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable replay frame {path.name}")
    return image


def _encode(path, codec, backend, frames, first):
    h, w = first.shape[:2]
    # YUV420 codecs require even dimensions. Preserve odd edge pixels if present.
    size = (w + w % 2, h + h % 2)
    writer = cv2.VideoWriter(str(path), backend, cv2.VideoWriter_fourcc(*codec), FPS, size)
    count = max(len(frames), FPS)
    try:
        if not writer.isOpened():
            return False
        for i, source in enumerate(frames):
            image = first if i == 0 else _read(source)
            if image.shape != first.shape:
                raise ValueError(f"Frame size changed at {source.name}")
            if size != (w, h):
                image = cv2.copyMakeBorder(image, 0, h % 2, 0, w % 2, cv2.BORDER_REPLICATE)
            writer.write(image)
        for _ in range(count - len(frames)):
            writer.write(image)  # Hold the final frame for very short episodes.
    finally:
        writer.release()
    # Some backends open successfully but silently fail while writing.
    if not path.is_file() or not path.stat().st_size:
        return False
    video = cv2.VideoCapture(str(path))
    try:
        ok, decoded = video.read()
        return (ok and decoded.shape[1::-1] == size
                and round(video.get(cv2.CAP_PROP_FRAME_COUNT)) == count)
    finally:
        video.release()


def export_replay(run_dir) -> str:
    """Publish a verified replay atomically and return the filename within run_dir."""
    root = Path(run_dir)
    frames = sorted((p for p in (root / "frames").glob("*.jpg") if p.stem.isdecimal()),
                    key=lambda p: int(p.stem))
    if not frames:
        raise ValueError(f"No numbered JPEGs under {root / 'frames'}")
    first = _read(frames[0])
    with TemporaryDirectory(dir=root, prefix=".replay-") as scratch:
        for codec, extension, backend in _FORMATS:
            temp = Path(scratch) / f"{codec}.{extension}"
            try:
                valid = _encode(temp, codec, backend, frames, first)
            except cv2.error:
                continue
            if valid:
                name = f"replay.{extension}"
                temp.replace(root / name)
                return name
    raise RuntimeError("Replay export failed for H.264, MPEG-4 and MJPEG. Source frames retained.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    print(args.run_dir / export_replay(args.run_dir))
