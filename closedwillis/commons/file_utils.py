"""
File handling utilities for ClosedWillis.
"""

import os
from pathlib import Path
from typing import Union


def validate_file_exists(file_path: Union[str, Path]) -> Path:
    """
    Validate that a file exists.

    Args:
        file_path: Path to the file

    Returns:
        Path object of the validated file

    Raises:
        FileNotFoundError: If file does not exist
        ValueError: If path is a directory
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if path.is_dir():
        raise ValueError(f"Expected a file but got a directory: {file_path}")

    return path


def get_file_extension(file_path: Union[str, Path]) -> str:
    """
    Get the file extension (without the dot).

    Args:
        file_path: Path to the file

    Returns:
        File extension in lowercase
    """
    return Path(file_path).suffix.lstrip('.').lower()


def ensure_output_dir(dir_path: Union[str, Path]) -> Path:
    """
    Ensure output directory exists, creating it if necessary.

    Args:
        dir_path: Path to the directory

    Returns:
        Path object of the directory
    """
    path = Path(dir_path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_file_size(file_path: Union[str, Path]) -> int:
    """
    Get file size in bytes.

    Args:
        file_path: Path to the file

    Returns:
        File size in bytes
    """
    return Path(file_path).stat().st_size


def is_video_file(file_path: Union[str, Path]) -> bool:
    """
    Check if file is a video file based on extension.

    Args:
        file_path: Path to the file

    Returns:
        True if file appears to be a video
    """
    video_extensions = {'mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv', 'webm'}
    return get_file_extension(file_path) in video_extensions


def is_audio_file(file_path: Union[str, Path]) -> bool:
    """
    Check if file is an audio file based on extension.

    Args:
        file_path: Path to the file

    Returns:
        True if file appears to be audio
    """
    audio_extensions = {'wav', 'mp3', 'flac', 'ogg', 'm4a', 'aac', 'wma'}
    return get_file_extension(file_path) in audio_extensions
