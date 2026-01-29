"""
Audio processing utilities for ClosedWillis.
"""

import librosa
import numpy as np
import soundfile as sf
from pathlib import Path
from typing import Union, Tuple, Optional


def load_audio(
    audio_path: Union[str, Path],
    sr: Optional[int] = None,
    mono: bool = True
) -> Tuple[np.ndarray, int]:
    """
    Load an audio file.

    Args:
        audio_path: Path to the audio file
        sr: Target sample rate (None to use native rate)
        mono: Convert to mono if True

    Returns:
        Tuple of (audio data, sample rate)
    """
    audio, sample_rate = librosa.load(str(audio_path), sr=sr, mono=mono)
    return audio, sample_rate


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """
    Resample audio to a different sample rate.

    Args:
        audio: Audio data
        orig_sr: Original sample rate
        target_sr: Target sample rate

    Returns:
        Resampled audio
    """
    if orig_sr == target_sr:
        return audio

    return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)


def get_audio_duration(audio_path: Union[str, Path]) -> float:
    """
    Get duration of audio file in seconds.

    Args:
        audio_path: Path to the audio file

    Returns:
        Duration in seconds
    """
    return librosa.get_duration(path=str(audio_path))


def save_audio(
    audio_path: Union[str, Path],
    audio: np.ndarray,
    sample_rate: int
) -> None:
    """
    Save audio to file.

    Args:
        audio_path: Output path
        audio: Audio data
        sample_rate: Sample rate
    """
    sf.write(str(audio_path), audio, sample_rate)


def normalize_audio(audio: np.ndarray, target_db: float = -20.0) -> np.ndarray:
    """
    Normalize audio to target dB level.

    Args:
        audio: Audio data
        target_db: Target dB level

    Returns:
        Normalized audio
    """
    # Calculate current RMS
    rms = np.sqrt(np.mean(audio ** 2))

    if rms == 0:
        return audio

    # Convert target dB to amplitude
    target_rms = 10 ** (target_db / 20)

    # Normalize
    return audio * (target_rms / rms)


def split_audio_by_silence(
    audio: np.ndarray,
    sample_rate: int,
    min_silence_len: float = 0.3,
    silence_thresh: float = -40.0
) -> list:
    """
    Split audio into segments based on silence.

    Args:
        audio: Audio data
        sample_rate: Sample rate
        min_silence_len: Minimum silence length in seconds
        silence_thresh: Silence threshold in dB

    Returns:
        List of (start_time, end_time) tuples in seconds
    """
    # Convert to frames
    min_silence_frames = int(min_silence_len * sample_rate)

    # Get intervals
    intervals = librosa.effects.split(
        audio,
        top_db=-silence_thresh,
        frame_length=2048,
        hop_length=512
    )

    # Convert to time
    segments = []
    for start_frame, end_frame in intervals:
        start_time = start_frame / sample_rate
        end_time = end_frame / sample_rate
        segments.append((start_time, end_time))

    return segments


def extract_audio_segment(
    audio: np.ndarray,
    sample_rate: int,
    start_time: float,
    end_time: float
) -> np.ndarray:
    """
    Extract a segment from audio.

    Args:
        audio: Audio data
        sample_rate: Sample rate
        start_time: Start time in seconds
        end_time: End time in seconds

    Returns:
        Audio segment
    """
    start_sample = int(start_time * sample_rate)
    end_sample = int(end_time * sample_rate)

    return audio[start_sample:end_sample]


def calculate_rms_energy(audio: np.ndarray, frame_length: int = 2048, hop_length: int = 512) -> np.ndarray:
    """
    Calculate RMS energy over time.

    Args:
        audio: Audio data
        frame_length: Frame length for analysis
        hop_length: Hop length between frames

    Returns:
        RMS energy array
    """
    return librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]


def calculate_zero_crossing_rate(audio: np.ndarray, frame_length: int = 2048, hop_length: int = 512) -> np.ndarray:
    """
    Calculate zero crossing rate.

    Args:
        audio: Audio data
        frame_length: Frame length for analysis
        hop_length: Hop length between frames

    Returns:
        Zero crossing rate array
    """
    return librosa.feature.zero_crossing_rate(audio, frame_length=frame_length, hop_length=hop_length)[0]
