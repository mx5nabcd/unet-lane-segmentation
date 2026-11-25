"""Build paired road images and lane masks from TuSimple JSON Lines files."""

import argparse
import hashlib
import json
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw


def frame_path(root, raw_file):
    if not isinstance(raw_file, str) or not raw_file.strip():
        raise ValueError("raw_file must be a relative image path")
    relative = PureWindowsPath(raw_file)
    if relative.anchor or ".." in relative.parts:
        raise ValueError(f"raw_file must stay under the dataset root: {raw_file}")
    frame = root.joinpath(*relative.parts).resolve()
    if not frame.is_relative_to(root):
        raise ValueError(f"raw_file points outside the dataset root: {raw_file}")
    return frame


def lane_mask(size, lanes, heights, radius):
    width, height = size
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    if not isinstance(heights, list) or any(type(y) is not int for y in heights):
        raise ValueError("h_samples must be a list of integer pixel coordinates")
    if not isinstance(lanes, list):
        raise ValueError("lanes must be a list of coordinate lists")
    for lane in lanes:
        if not isinstance(lane, list) or len(lane) != len(heights):
            raise ValueError("each lane must contain one x coordinate per h_samples entry")
        for x, y in zip(lane, heights):
            if type(x) is not int:
                raise ValueError("lane coordinates must be integers")
            # TuSimple marks missing lane points with a negative x value.
            if 0 <= x < width and 0 <= y < height:
                draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)
    return mask


def write_sample(record, root, staging_dir, radius):
    frame = frame_path(root, record["raw_file"])
    # TuSimple clip folders commonly use the same basename (20.jpg).
    relative_path = frame.relative_to(root).as_posix()
    digest = hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:16]
    filename = f"{frame.stem}-{digest}.png"
    image_out = staging_dir / "images" / filename
    if image_out.exists():
        raise ValueError(f"duplicate frame: {relative_path}")
    with Image.open(frame) as image:
        mask = lane_mask(image.size, record["lanes"], record["h_samples"], radius)
        image.convert("RGB").save(image_out, compress_level=1)
        mask.save(staging_dir / "masks" / filename)


def prepare(dataset_root, labels, output_dir, radius):
    root = dataset_root.resolve()
    if not root.is_dir():
        raise ValueError(f"dataset root is not a directory: {root}")
    if radius < 1:
        raise ValueError("radius must be at least 1 pixel")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError(f"choose a new or empty output directory: {output_dir}")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with TemporaryDirectory(dir=output_dir.parent) as temporary:
        # Publish the two folders together only after all labels have succeeded.
        staging = Path(temporary) / "prepared"
        (staging / "images").mkdir(parents=True)
        (staging / "masks").mkdir()
        for label_file in labels:
            with label_file.open(encoding="utf-8-sig") as lines:
                for line_number, line in enumerate(lines, start=1):
                    if not line.strip():
                        continue
                    try:
                        write_sample(json.loads(line), root, staging, radius)
                    except (KeyError, OSError, TypeError, ValueError) as error:
                        raise ValueError(f"{label_file}:{line_number}: {error}") from error
                    count += 1
        if not count:
            raise ValueError("no labeled frames found")
        if output_dir.is_dir():
            output_dir.rmdir()  # Only succeeds for an empty destination.
        staging.rename(output_dir)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path,
                        help="directory containing the clip paths used in raw_file")
    parser.add_argument("--labels", required=True, nargs="+", type=Path,
                        help="one or more TuSimple JSON Lines label files")
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="new or empty directory for images/ and masks/")
    parser.add_argument("--radius", default=17, type=int,
                        help="lane point radius in source image pixels (default: 17)")
    args = parser.parse_args()
    try:
        count = prepare(args.dataset_root, args.labels, args.output_dir, args.radius)
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")
    print(f"Prepared {count} image/mask pairs in {args.output_dir}")


if __name__ == "__main__":
    main()
