"""Overlay the U-Net's predicted lane pixels on a dashcam video."""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from train import preprocess_rgb


def overlay_lanes(frame, model, input_size, threshold, roi_start):
    import cv2
    import numpy as np

    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = preprocess_rgb(rgb, input_size)
    probabilities = np.asarray(model(image[None, ...], training=False))[0, :, :, 0]
    scores = cv2.resize(probabilities, (width, height), interpolation=cv2.INTER_LINEAR)

    # Limit the overlay to the road-facing part of the original frame.
    first_row = int(height * roi_start)
    frame[first_row:][scores[first_row:] >= threshold] = (0, 0, 255)
    return frame


def write_video(model, source, destination, codec, threshold, roi_start):
    import cv2

    if len(model.input_shape) != 4 or len(model.output_shape) != 4:
        raise ValueError('Expected batched image input and output tensors.')
    _, input_height, input_width, channels = model.input_shape
    if not input_height or not input_width or channels != 3 or model.output_shape[-1] != 1:
        raise ValueError('Expected a fixed-size RGB input and a single-channel probability map.')

    capture = cv2.VideoCapture(str(source))
    writer = None
    try:
        success, frame = capture.read()
        if not success:
            raise ValueError(f'Cannot decode the first video frame: {source}')
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f'Cannot determine playback frame rate: {source}')
        height, width = frame.shape[:2]
        writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*codec), fps, (width, height))
        if not writer.isOpened():
            raise OSError(f'OpenCV could not open the {codec} video encoder.')

        count = 0
        while success:
            if frame.shape[:2] != (height, width):
                raise ValueError('Frame size changed during decoding.')
            writer.write(overlay_lanes(frame, model, (input_height, input_width), threshold, roi_start))
            count += 1
            success, frame = capture.read()
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    # Some codecs silently crop odd frame dimensions. Check the saved video.
    encoded = cv2.VideoCapture(str(destination))
    try:
        readable, saved_frame = encoded.read()
        if not readable or saved_frame.shape[:2] != (height, width):
            raise OSError('The encoder could not preserve the source video dimensions.')
        if not math.isclose(encoded.get(cv2.CAP_PROP_FPS), fps, abs_tol=0.001, rel_tol=0.0001):
            raise OSError('The encoder could not preserve the source frame rate.')
        saved_count = encoded.get(cv2.CAP_PROP_FRAME_COUNT)
        if saved_count > 0 and round(saved_count) != count:
            raise OSError(f'The encoder reported {saved_count:g} frames, expected {count}.')
    finally:
        encoded.release()
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True, help='Trained Keras model (.keras)')
    parser.add_argument('--input', type=Path, required=True, help='Source video')
    parser.add_argument('--output', type=Path, required=True, help='New video file (.mp4 or .avi, no audio)')
    parser.add_argument('--threshold', type=float, default=0.5, help='Minimum lane probability (default: 0.5)')
    parser.add_argument('--roi-start', type=float, default=570 / 1080,
                        help='Top of overlay as a fraction of frame height (default: 570/1080; 0 for full frame)')
    args = parser.parse_args()

    if not 0 <= args.threshold <= 1 or not 0 <= args.roi_start < 1:
        parser.error('--threshold must be in [0, 1] and --roi-start in [0, 1).')
    for path in (args.model, args.input):
        if not path.is_file():
            parser.error(f'File not found: {path}')
    if args.output.exists() or args.output.is_symlink():
        parser.error(f'Output already exists: {args.output}')
    codecs = {'.mp4': 'mp4v', '.avi': 'MJPG'}
    suffix = args.output.suffix.lower()
    if suffix not in codecs:
        parser.error('--output must end in .mp4 or .avi.')

    try:
        from tensorflow import keras

        model = keras.models.load_model(args.model, compile=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as work_dir:
            staged = Path(work_dir) / f'lanes{suffix}'
            count = write_video(model, args.input, staged, codecs[suffix], args.threshold, args.roi_start)
            # Reserve the destination exclusively before publishing the complete video.
            args.output.touch(exist_ok=False)
            try:
                staged.replace(args.output)
            except OSError:
                args.output.unlink()
                raise
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')
    print(f'Saved {count} frames to {args.output}')


if __name__ == '__main__':
    main()
