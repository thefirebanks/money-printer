"""I/O utilities for reading/writing video frames."""

import os
from glob import glob
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray


SUPPORTED_EXTENSIONS = [
    "bmp", "pbm", "pgm", "ppm", "sr", "ras",
    "jpeg", "jpg", "jpe", "jp2", "tiff", "tif", "png"
]


def read_images(image_dir: str | Path) -> list[NDArray[np.uint8]]:
    """Read all images from a directory.

    Parameters
    ----------
    image_dir : str or Path
        Directory containing image frames.

    Returns
    -------
    list
        List of images as numpy arrays.

    Raises
    ------
    RuntimeError
        If any images fail to load.
    FileNotFoundError
        If the directory doesn't exist.
    """
    image_dir = Path(image_dir)
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    search_paths = [str(image_dir / f"*.{ext}") for ext in SUPPORTED_EXTENSIONS]
    image_files = sorted(sum([glob(p) for p in search_paths], []))

    if not image_files:
        raise RuntimeError(f"No images found in {image_dir}")

    images = [cv2.imread(f, cv2.IMREAD_UNCHANGED | cv2.IMREAD_COLOR) for f in image_files]

    if any(img is None for img in images):
        raise RuntimeError(f"Failed to read one or more images in {image_dir}")

    return images


def write_images(images: list[NDArray[np.uint8]], output_dir: str | Path, prefix: str = "frame") -> list[Path]:
    """Write images to a directory.

    Parameters
    ----------
    images : list
        List of image arrays to write.
    output_dir : str or Path
        Output directory.
    prefix : str
        Filename prefix for output frames.

    Returns
    -------
    list[Path]
        Paths to the written files.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = []
    for idx, image in enumerate(images):
        path = output_dir / f"{prefix}{idx:04d}.png"
        cv2.imwrite(str(path), image)
        paths.append(path)

    return paths


def video_frame_generator(filename: str | Path):
    """Generator that yields frames from a video file.

    Parameters
    ----------
    filename : str or Path
        Path to the video file.

    Yields
    ------
    numpy.ndarray or None
        Frame arrays, or None when video ends.
    """
    video = cv2.VideoCapture(str(filename))

    while video.isOpened():
        ret, frame = video.read()
        if ret:
            yield frame
        else:
            break

    video.release()
    yield None


def extract_frames_from_video(
    video_path: str | Path,
    output_dir: str | Path,
    max_frames: int = 200,
    skip_frames: int = 0,
    scale: float = 1.0,
) -> int:
    """Extract frames from a video file.

    Parameters
    ----------
    video_path : str or Path
        Path to source video.
    output_dir : str or Path
        Directory to save frames.
    max_frames : int
        Maximum number of frames to extract.
    skip_frames : int
        Number of initial frames to skip.
    scale : float
        Scale factor for resizing frames (1.0 = no resize).

    Returns
    -------
    int
        Number of frames extracted.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame_gen = video_frame_generator(video_path)

    # Skip initial frames
    for _ in range(skip_frames):
        frame = next(frame_gen)
        if frame is None:
            return 0

    count = 0
    for frame in frame_gen:
        if frame is None or count >= max_frames:
            break

        if scale != 1.0:
            frame = cv2.resize(frame, (0, 0), None, scale, scale)

        out_path = output_dir / f"{count:03d}.png"
        cv2.imwrite(str(out_path), frame)
        count += 1

        if count % 20 == 0:
            print(f"Extracted {count} frames...")

    return count


def frames_to_gif(
    input_dir: str | Path,
    output_path: str | Path,
    fps: int = 30,
) -> bool:
    """Convert image frames to a GIF using ffmpeg.

    Parameters
    ----------
    input_dir : str or Path
        Directory containing numbered PNG frames.
    output_path : str or Path
        Output GIF path.
    fps : int
        Frames per second for the output GIF.

    Returns
    -------
    bool
        True if successful.
    """
    import subprocess

    input_dir = Path(input_dir)
    output_path = Path(output_path)

    # Find the frame pattern
    frames = sorted(input_dir.glob("*.png"))
    if not frames:
        print(f"No PNG frames found in {input_dir}")
        return False

    # Use ffmpeg to create GIF
    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", str(input_dir / "frame%04d.png"),
        "-vf", "split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse",
        str(output_path)
    ]

    try:
        subprocess.run(cmd, check=True, capture_output=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"ffmpeg failed: {e.stderr.decode()}")
        return False
    except FileNotFoundError:
        print("ffmpeg not found. Please install ffmpeg to create GIFs.")
        return False


def frames_to_mp4(
    input_dir: str | Path,
    output_path: str | Path,
    fps: int = 30,
) -> bool:
    """Convert image frames to MP4 using ffmpeg.

    Parameters
    ----------
    input_dir : str or Path
        Directory containing numbered PNG frames.
    output_path : str or Path
        Output MP4 path.
    fps : int
        Frames per second for the output video.

    Returns
    -------
    bool
        True if successful.
    """
    import subprocess

    input_dir = Path(input_dir)
    output_path = Path(output_path)

    frames = sorted(input_dir.glob("*.png"))
    if not frames:
        print(f"No PNG frames found in {input_dir}")
        return False

    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", str(input_dir / "frame%04d.png"),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        str(output_path)
    ]

    try:
        subprocess.run(cmd, check=True, capture_output=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"ffmpeg failed: {e.stderr.decode()}")
        return False
    except FileNotFoundError:
        print("ffmpeg not found. Please install ffmpeg to create videos.")
        return False
