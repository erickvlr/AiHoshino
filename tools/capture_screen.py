from __future__ import annotations

import argparse
from pathlib import Path

import mss
from PIL import Image


def capture_screen(output: Path, max_width: int, jpeg_quality: int) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with mss.mss() as screen_capture:
        monitor = screen_capture.monitors[0]
        shot = screen_capture.grab(monitor)

    image = Image.frombytes("RGB", shot.size, shot.rgb)
    if image.width > max_width:
        ratio = max_width / float(image.width)
        new_height = max(1, int(image.height * ratio))
        image = image.resize((max_width, new_height), Image.Resampling.LANCZOS)

    image.save(output, format="JPEG", quality=jpeg_quality, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-width", type=int, default=1280)
    parser.add_argument("--quality", type=int, default=85)
    args = parser.parse_args()

    capture_screen(Path(args.output), max(320, args.max_width), max(20, min(95, args.quality)))


if __name__ == "__main__":
    main()
