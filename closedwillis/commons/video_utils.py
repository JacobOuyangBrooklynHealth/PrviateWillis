"""
Video processing utilities for ClosedWillis.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Union, Tuple, Optional, List, Dict


def load_video(video_path: Union[str, Path]) -> cv2.VideoCapture:
    """
    Load a video file.

    Args:
        video_path: Path to the video file

    Returns:
        OpenCV VideoCapture object

    Raises:
        ValueError: If video cannot be opened
    """
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    return cap


def get_video_properties(video_path: Union[str, Path]) -> Dict[str, float]:
    """
    Get video properties including fps, frame count, duration, and resolution.

    Args:
        video_path: Path to the video file

    Returns:
        Dictionary with video properties
    """
    cap = load_video(video_path)

    properties = {
        'fps': cap.get(cv2.CAP_PROP_FPS),
        'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }

    properties['duration'] = properties['frame_count'] / properties['fps'] if properties['fps'] > 0 else 0

    cap.release()

    return properties


def extract_frames(
    video_path: Union[str, Path],
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    step: int = 1
) -> List[np.ndarray]:
    """
    Extract frames from a video.

    Args:
        video_path: Path to the video file
        start_frame: Starting frame index
        end_frame: Ending frame index (None for all frames)
        step: Frame step size

    Returns:
        List of frames as numpy arrays (BGR format)
    """
    cap = load_video(video_path)
    frames = []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if end_frame is None:
        end_frame = total_frames

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    for frame_idx in range(start_frame, min(end_frame, total_frames), step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()

        if not ret:
            break

        frames.append(frame)

    cap.release()

    return frames


def extract_frame_at_time(video_path: Union[str, Path], time_seconds: float) -> Optional[np.ndarray]:
    """
    Extract a single frame at a specific time.

    Args:
        video_path: Path to the video file
        time_seconds: Time in seconds

    Returns:
        Frame as numpy array or None if extraction fails
    """
    cap = load_video(video_path)

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_idx = int(time_seconds * fps)

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()

    cap.release()

    return frame if ret else None


def resize_frame(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """
    Resize a frame to specified dimensions.

    Args:
        frame: Input frame
        width: Target width
        height: Target height

    Returns:
        Resized frame
    """
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)


def frame_to_rgb(frame: np.ndarray) -> np.ndarray:
    """
    Convert BGR frame to RGB.

    Args:
        frame: BGR frame from OpenCV

    Returns:
        RGB frame
    """
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def frame_to_grayscale(frame: np.ndarray) -> np.ndarray:
    """
    Convert frame to grayscale.

    Args:
        frame: Input frame (BGR or RGB)

    Returns:
        Grayscale frame
    """
    if len(frame.shape) == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return frame
