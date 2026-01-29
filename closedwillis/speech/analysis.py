"""
Speech pattern analysis.
"""

import numpy as np
import pandas as pd
import librosa
from pathlib import Path
from typing import Union, Dict, List, Tuple, Optional
from closedwillis.commons.audio_utils import (
    load_audio,
    get_audio_duration,
    split_audio_by_silence,
    calculate_rms_energy
)
from closedwillis.commons.data_utils import calculate_statistics


class SpeechAnalyzer:
    """Analyze speech patterns from audio."""

    def __init__(
        self,
        sample_rate: int = 16000,
        silence_threshold: float = -40.0,
        min_silence_duration: float = 0.15
    ):
        """
        Initialize the speech analyzer.

        Args:
            sample_rate: Target sample rate for audio processing
            silence_threshold: Silence threshold in dB
            min_silence_duration: Minimum silence duration in seconds
        """
        self.sample_rate = sample_rate
        self.silence_threshold = silence_threshold
        self.min_silence_duration = min_silence_duration

    def analyze(self, audio_path: Union[str, Path]) -> Dict:
        """
        Analyze speech patterns in an audio file.

        Args:
            audio_path: Path to audio file

        Returns:
            Dictionary with analysis results
        """
        # Load audio
        audio, sr = load_audio(audio_path, sr=self.sample_rate)
        duration = get_audio_duration(audio_path)

        # Detect speech segments
        speech_segments = split_audio_by_silence(
            audio,
            sr,
            min_silence_len=self.min_silence_duration,
            silence_thresh=self.silence_threshold
        )

        # Calculate pause statistics
        pause_stats = self._calculate_pause_statistics(speech_segments, duration)

        # Calculate speech rate
        speech_rate = self._calculate_speech_rate(speech_segments, duration)

        # Calculate energy statistics
        energy_stats = self._calculate_energy_statistics(audio, sr)

        # Calculate pitch statistics
        pitch_stats = self._calculate_pitch_statistics(audio, sr)

        # Calculate timing features
        timing_features = self._calculate_timing_features(speech_segments)

        # Combine all results
        results = {
            'duration': duration,
            'num_speech_segments': len(speech_segments),
            'speech_segments': speech_segments,
            **pause_stats,
            **speech_rate,
            **energy_stats,
            **pitch_stats,
            **timing_features
        }

        return results

    def _calculate_pause_statistics(
        self,
        segments: List[Tuple[float, float]],
        total_duration: float
    ) -> Dict:
        """Calculate pause duration and frequency statistics."""
        if len(segments) == 0:
            return {
                'total_speech_time': 0.0,
                'total_pause_time': total_duration,
                'speech_time_ratio': 0.0,
                'num_pauses': 0,
                'mean_pause_duration': 0.0,
                'std_pause_duration': 0.0,
                'max_pause_duration': 0.0,
                'min_pause_duration': 0.0
            }

        # Calculate speech time
        speech_time = sum(end - start for start, end in segments)
        pause_time = total_duration - speech_time

        # Calculate pause durations
        pauses = []
        for i in range(len(segments) - 1):
            pause_duration = segments[i + 1][0] - segments[i][1]
            if pause_duration > 0:
                pauses.append(pause_duration)

        pause_stats = calculate_statistics(np.array(pauses)) if pauses else {
            'mean': 0, 'std': 0, 'max': 0, 'min': 0
        }

        return {
            'total_speech_time': speech_time,
            'total_pause_time': pause_time,
            'speech_time_ratio': speech_time / total_duration if total_duration > 0 else 0,
            'num_pauses': len(pauses),
            'mean_pause_duration': pause_stats['mean'],
            'std_pause_duration': pause_stats['std'],
            'max_pause_duration': pause_stats['max'],
            'min_pause_duration': pause_stats['min']
        }

    def _calculate_speech_rate(
        self,
        segments: List[Tuple[float, float]],
        total_duration: float
    ) -> Dict:
        """Calculate speech rate metrics."""
        if len(segments) == 0:
            return {
                'speech_rate_spm': 0.0,  # segments per minute
                'articulation_rate': 0.0
            }

        speech_time = sum(end - start for start, end in segments)

        # Speech rate (segments per minute)
        spm = (len(segments) / total_duration) * 60 if total_duration > 0 else 0

        # Articulation rate (segments per minute of actual speech)
        articulation_rate = (len(segments) / speech_time) * 60 if speech_time > 0 else 0

        return {
            'speech_rate_spm': spm,
            'articulation_rate': articulation_rate
        }

    def _calculate_energy_statistics(self, audio: np.ndarray, sr: int) -> Dict:
        """Calculate energy-related statistics."""
        # Calculate RMS energy
        rms = calculate_rms_energy(audio)

        # Convert to dB
        rms_db = librosa.amplitude_to_db(rms, ref=np.max)

        stats = calculate_statistics(rms_db)

        return {
            'energy_mean_db': stats['mean'],
            'energy_std_db': stats['std'],
            'energy_max_db': stats['max'],
            'energy_min_db': stats['min'],
            'energy_range_db': stats['max'] - stats['min']
        }

    def _calculate_pitch_statistics(self, audio: np.ndarray, sr: int) -> Dict:
        """Calculate pitch-related statistics."""
        # Extract pitch using librosa
        pitches, magnitudes = librosa.piptrack(y=audio, sr=sr)

        # Get pitch values (take max magnitude per frame)
        pitch_values = []
        for i in range(pitches.shape[1]):
            index = magnitudes[:, i].argmax()
            pitch = pitches[index, i]
            if pitch > 0:  # Only include voiced frames
                pitch_values.append(pitch)

        if len(pitch_values) == 0:
            return {
                'pitch_mean_hz': 0.0,
                'pitch_std_hz': 0.0,
                'pitch_max_hz': 0.0,
                'pitch_min_hz': 0.0,
                'pitch_range_hz': 0.0,
                'voiced_frame_ratio': 0.0
            }

        pitch_array = np.array(pitch_values)
        stats = calculate_statistics(pitch_array)

        return {
            'pitch_mean_hz': stats['mean'],
            'pitch_std_hz': stats['std'],
            'pitch_max_hz': stats['max'],
            'pitch_min_hz': stats['min'],
            'pitch_range_hz': stats['max'] - stats['min'],
            'voiced_frame_ratio': len(pitch_values) / pitches.shape[1]
        }

    def _calculate_timing_features(self, segments: List[Tuple[float, float]]) -> Dict:
        """Calculate timing-related features."""
        if len(segments) == 0:
            return {
                'mean_segment_duration': 0.0,
                'std_segment_duration': 0.0,
                'max_segment_duration': 0.0,
                'min_segment_duration': 0.0
            }

        durations = [end - start for start, end in segments]
        stats = calculate_statistics(np.array(durations))

        return {
            'mean_segment_duration': stats['mean'],
            'std_segment_duration': stats['std'],
            'max_segment_duration': stats['max'],
            'min_segment_duration': stats['min']
        }


def analyze_speech(
    audio_path: Union[str, Path],
    sample_rate: int = 16000,
    silence_threshold: float = -40.0,
    min_silence_duration: float = 0.15,
    output_csv: Optional[Union[str, Path]] = None
) -> Dict:
    """
    Analyze speech patterns from audio file.

    Args:
        audio_path: Path to audio file
        sample_rate: Target sample rate
        silence_threshold: Silence threshold in dB
        min_silence_duration: Minimum silence duration in seconds
        output_csv: Optional path to save results

    Returns:
        Dictionary with analysis results including:
        - duration: Total audio duration
        - num_speech_segments: Number of speech segments
        - speech_segments: List of (start, end) times for speech
        - pause statistics: Mean, std, max, min pause durations
        - speech_rate: Segments per minute metrics
        - energy statistics: RMS energy metrics
        - pitch statistics: Pitch metrics
        - timing features: Segment duration metrics
    """
    analyzer = SpeechAnalyzer(
        sample_rate=sample_rate,
        silence_threshold=silence_threshold,
        min_silence_duration=min_silence_duration
    )

    results = analyzer.analyze(audio_path)

    # Save to CSV if requested
    if output_csv is not None:
        # Create DataFrame from results (excluding list fields)
        csv_data = {k: v for k, v in results.items() if not isinstance(v, list)}
        df = pd.DataFrame([csv_data])
        df.to_csv(output_csv, index=False)

    return results


def compare_speech(
    audio_path1: Union[str, Path],
    audio_path2: Union[str, Path],
    sample_rate: int = 16000
) -> Dict:
    """
    Compare speech patterns between two audio files.

    Args:
        audio_path1: Path to first audio file
        audio_path2: Path to second audio file
        sample_rate: Target sample rate

    Returns:
        Dictionary with comparison results
    """
    results1 = analyze_speech(audio_path1, sample_rate=sample_rate)
    results2 = analyze_speech(audio_path2, sample_rate=sample_rate)

    comparison = {
        'audio1': str(audio_path1),
        'audio2': str(audio_path2),
        'audio1_results': results1,
        'audio2_results': results2,
        'differences': {}
    }

    # Calculate differences in key metrics
    numeric_keys = [k for k, v in results1.items() if isinstance(v, (int, float))]

    for key in numeric_keys:
        if key in results2:
            diff = results2[key] - results1[key]
            pct_change = (diff / results1[key] * 100) if results1[key] != 0 else 0
            comparison['differences'][key] = {
                'absolute_diff': diff,
                'percent_change': pct_change
            }

    return comparison
