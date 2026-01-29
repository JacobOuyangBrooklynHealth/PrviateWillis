"""
Example: Voice Analysis

This example demonstrates how to analyze voice characteristics from audio.
"""

from closedwillis.voice import analyze_voice

# Basic usage
print("Analyzing voice characteristics...")
results = analyze_voice(
    audio_path='path/to/recording.wav',
    sample_rate=16000,
    output_csv='voice_features.csv'
)

# Print spectral features
print("\nSpectral Features:")
print(f"  Spectral centroid: {results['spectral_centroid_mean']:.2f} Hz")
print(f"  Spectral rolloff: {results['spectral_rolloff_mean']:.2f} Hz")
print(f"  Spectral bandwidth: {results['spectral_bandwidth_mean']:.2f} Hz")
print(f"  Spectral flatness: {results['spectral_flatness_mean']:.4f}")
print(f"  Zero crossing rate: {results['zero_crossing_rate_mean']:.4f}")

# Print prosodic features
print("\nProsodic Features:")
print(f"  F0 mean: {results['f0_mean']:.2f} Hz")
print(f"  F0 std: {results['f0_std']:.2f} Hz")
print(f"  F0 range: {results['f0_range']:.2f} Hz")
print(f"  Voiced ratio: {results['voiced_ratio']:.2%}")
print(f"  RMS energy mean: {results['rms_energy_mean']:.2f} dB")

# Print voice quality features
print("\nVoice Quality Features:")
print(f"  HNR proxy: {results['hnr_proxy']:.2f} dB")
print(f"  Jitter: {results['jitter']:.4f}")
print(f"  Shimmer: {results['shimmer']:.4f}")

# Print formant estimates
print("\nFormant Estimates:")
print(f"  F1: {results['formant_f1_mean']:.2f} Hz")
print(f"  F2: {results['formant_f2_mean']:.2f} Hz")
print(f"  F3: {results['formant_f3_mean']:.2f} Hz")

# Print MFCC statistics (first 5 coefficients)
print("\nMFCC Statistics (first 5 coefficients):")
for i in range(1, 6):
    mean_key = f'mfcc{i}_mean'
    std_key = f'mfcc{i}_std'
    if mean_key in results:
        print(f"  MFCC {i}: mean={results[mean_key]:.4f}, std={results[std_key]:.4f}")

# Compare two voice recordings
print("\n\nComparing two voice recordings...")
from closedwillis.voice import compare_voice

comparison = compare_voice(
    audio_path1='path/to/recording1.wav',
    audio_path2='path/to/recording2.wav'
)

print("\nKey differences:")
for key in ['f0_mean', 'spectral_centroid_mean', 'hnr_proxy', 'jitter']:
    if key in comparison['differences']:
        diff = comparison['differences'][key]
        print(f"  {key}:")
        print(f"    Absolute diff: {diff['absolute_diff']:.4f}")
        print(f"    Percent change: {diff['percent_change']:.2f}%")
