"""
Voice feature extraction and analysis.
"""

import numpy as np
import pandas as pd
import librosa
from pathlib import Path
from typing import Union, Dict, Optional
from closedwillis.commons.audio_utils import load_audio, get_audio_duration
from closedwillis.commons.data_utils import calculate_statistics


class VoiceAnalyzer:
    """Extract and analyze voice characteristics."""

    def __init__(self, sample_rate: int = 16000):
        """
        Initialize the voice analyzer.

        Args:
            sample_rate: Target sample rate for audio processing
        """
        self.sample_rate = sample_rate

    def analyze(self, audio_path: Union[str, Path]) -> Dict:
        """
        Analyze voice characteristics from audio file.

        Args:
            audio_path: Path to audio file

        Returns:
            Dictionary with voice features
        """
        # Load audio
        audio, sr = load_audio(audio_path, sr=self.sample_rate)
        duration = get_audio_duration(audio_path)

        # Extract various voice features
        results = {
            'duration': duration,
            **self._extract_spectral_features(audio, sr),
            **self._extract_prosodic_features(audio, sr),
            **self._extract_voice_quality_features(audio, sr),
            **self._extract_mfcc_features(audio, sr),
            **self._extract_formant_features(audio, sr)
        }

        return results

    def _extract_spectral_features(self, audio: np.ndarray, sr: int) -> Dict:
        """Extract spectral features."""
        # Spectral centroid
        spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
        centroid_stats = calculate_statistics(spectral_centroids)

        # Spectral rolloff
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)[0]
        rolloff_stats = calculate_statistics(spectral_rolloff)

        # Spectral bandwidth
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)[0]
        bandwidth_stats = calculate_statistics(spectral_bandwidth)

        # Spectral flatness
        spectral_flatness = librosa.feature.spectral_flatness(y=audio)[0]
        flatness_stats = calculate_statistics(spectral_flatness)

        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(audio)[0]
        zcr_stats = calculate_statistics(zcr)

        return {
            'spectral_centroid_mean': centroid_stats['mean'],
            'spectral_centroid_std': centroid_stats['std'],
            'spectral_rolloff_mean': rolloff_stats['mean'],
            'spectral_rolloff_std': rolloff_stats['std'],
            'spectral_bandwidth_mean': bandwidth_stats['mean'],
            'spectral_bandwidth_std': bandwidth_stats['std'],
            'spectral_flatness_mean': flatness_stats['mean'],
            'spectral_flatness_std': flatness_stats['std'],
            'zero_crossing_rate_mean': zcr_stats['mean'],
            'zero_crossing_rate_std': zcr_stats['std']
        }

    def _extract_prosodic_features(self, audio: np.ndarray, sr: int) -> Dict:
        """Extract prosodic features (pitch, energy, etc.)."""
        # Fundamental frequency (F0)
        f0, voiced_flag, voiced_probs = librosa.pyin(
            audio,
            fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C7'),
            sr=sr
        )

        # Filter out NaN values
        f0_valid = f0[~np.isnan(f0)]

        if len(f0_valid) > 0:
            f0_stats = calculate_statistics(f0_valid)
        else:
            f0_stats = {'mean': 0, 'std': 0, 'min': 0, 'max': 0}

        # RMS energy
        rms = librosa.feature.rms(y=audio)[0]
        rms_db = librosa.amplitude_to_db(rms, ref=np.max)
        rms_stats = calculate_statistics(rms_db)

        return {
            'f0_mean': f0_stats['mean'],
            'f0_std': f0_stats['std'],
            'f0_min': f0_stats['min'],
            'f0_max': f0_stats['max'],
            'f0_range': f0_stats['max'] - f0_stats['min'],
            'voiced_ratio': np.sum(~np.isnan(f0)) / len(f0) if len(f0) > 0 else 0,
            'rms_energy_mean': rms_stats['mean'],
            'rms_energy_std': rms_stats['std']
        }

    def _extract_voice_quality_features(self, audio: np.ndarray, sr: int) -> Dict:
        """Extract voice quality features."""
        # Harmonic-to-noise ratio (HNR) approximation
        # Using spectral flatness as a proxy
        spectral_flatness = librosa.feature.spectral_flatness(y=audio)[0]
        hnr_proxy = -10 * np.log10(np.mean(spectral_flatness) + 1e-10)

        # Jitter (pitch perturbation) - simplified calculation
        f0, _, _ = librosa.pyin(
            audio,
            fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C7'),
            sr=sr
        )

        f0_valid = f0[~np.isnan(f0)]
        if len(f0_valid) > 1:
            f0_diff = np.abs(np.diff(f0_valid))
            jitter = np.mean(f0_diff) / np.mean(f0_valid) if np.mean(f0_valid) > 0 else 0
        else:
            jitter = 0

        # Shimmer (amplitude perturbation) - simplified calculation
        rms = librosa.feature.rms(y=audio)[0]
        if len(rms) > 1:
            rms_diff = np.abs(np.diff(rms))
            shimmer = np.mean(rms_diff) / np.mean(rms) if np.mean(rms) > 0 else 0
        else:
            shimmer = 0

        return {
            'hnr_proxy': float(hnr_proxy),
            'jitter': float(jitter),
            'shimmer': float(shimmer)
        }

    def _extract_mfcc_features(self, audio: np.ndarray, sr: int) -> Dict:
        """Extract MFCC features."""
        # Extract MFCCs (13 coefficients)
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)

        # Calculate statistics for each coefficient
        mfcc_features = {}
        for i in range(13):
            stats = calculate_statistics(mfccs[i])
            mfcc_features[f'mfcc{i+1}_mean'] = stats['mean']
            mfcc_features[f'mfcc{i+1}_std'] = stats['std']

        return mfcc_features

    def _extract_formant_features(self, audio: np.ndarray, sr: int) -> Dict:
        """Extract formant-related features (simplified)."""
        # Use LPC to estimate formants
        # This is a simplified approach; more sophisticated formant tracking
        # would require specialized algorithms

        # Calculate Linear Predictive Coding coefficients
        lpc_order = int(sr / 1000) + 2  # Rule of thumb for LPC order

        if len(audio) < lpc_order:
            return {
                'formant_f1_mean': 0,
                'formant_f2_mean': 0,
                'formant_f3_mean': 0
            }

        # For simplicity, estimate formants from spectral peaks
        # In a production system, use more sophisticated formant tracking
        S = np.abs(librosa.stft(audio))
        freqs = librosa.fft_frequencies(sr=sr)

        # Find average spectral peaks (rough formant estimation)
        mean_spectrum = np.mean(S, axis=1)

        # Find peaks in the spectrum
        from scipy.signal import find_peaks
        peaks, _ = find_peaks(mean_spectrum, distance=10)

        if len(peaks) >= 3:
            # Take first three peaks as rough formant estimates
            peak_freqs = freqs[peaks[:3]]
            f1, f2, f3 = peak_freqs[0], peak_freqs[1], peak_freqs[2]
        else:
            f1, f2, f3 = 0, 0, 0

        return {
            'formant_f1_mean': float(f1),
            'formant_f2_mean': float(f2),
            'formant_f3_mean': float(f3)
        }


def analyze_voice(
    audio_path: Union[str, Path],
    sample_rate: int = 16000,
    output_csv: Optional[Union[str, Path]] = None
) -> Dict:
    """
    Analyze voice characteristics from audio file.

    Args:
        audio_path: Path to audio file
        sample_rate: Target sample rate
        output_csv: Optional path to save results

    Returns:
        Dictionary with voice features including:
        - Spectral features: centroid, rolloff, bandwidth, flatness
        - Prosodic features: F0, energy
        - Voice quality: HNR, jitter, shimmer
        - MFCC coefficients
        - Formant estimates
    """
    analyzer = VoiceAnalyzer(sample_rate=sample_rate)
    results = analyzer.analyze(audio_path)

    # Save to CSV if requested
    if output_csv is not None:
        df = pd.DataFrame([results])
        df.to_csv(output_csv, index=False)

    return results


def compare_voice(
    audio_path1: Union[str, Path],
    audio_path2: Union[str, Path],
    sample_rate: int = 16000
) -> Dict:
    """
    Compare voice characteristics between two audio files.

    Args:
        audio_path1: Path to first audio file
        audio_path2: Path to second audio file
        sample_rate: Target sample rate

    Returns:
        Dictionary with comparison results
    """
    results1 = analyze_voice(audio_path1, sample_rate=sample_rate)
    results2 = analyze_voice(audio_path2, sample_rate=sample_rate)

    comparison = {
        'audio1': str(audio_path1),
        'audio2': str(audio_path2),
        'audio1_results': results1,
        'audio2_results': results2,
        'differences': {}
    }

    # Calculate differences in key metrics
    for key in results1:
        if isinstance(results1[key], (int, float)) and key in results2:
            diff = results2[key] - results1[key]
            pct_change = (diff / results1[key] * 100) if results1[key] != 0 else 0
            comparison['differences'][key] = {
                'absolute_diff': diff,
                'percent_change': pct_change
            }

    return comparison
