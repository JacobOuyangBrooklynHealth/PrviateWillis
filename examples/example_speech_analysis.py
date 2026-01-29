"""
Example: Speech Analysis

This example demonstrates how to analyze speech patterns from audio.
"""

from closedwillis.speech import analyze_speech

# Basic usage
print("Analyzing speech patterns...")
results = analyze_speech(
    audio_path='path/to/audio.wav',
    sample_rate=16000,
    silence_threshold=-40.0,
    min_silence_duration=0.15,
    output_csv='speech_results.csv'
)

# Print results
print(f"\nDuration: {results['duration']:.2f} seconds")
print(f"Number of speech segments: {results['num_speech_segments']}")
print(f"Total speech time: {results['total_speech_time']:.2f} seconds")
print(f"Total pause time: {results['total_pause_time']:.2f} seconds")
print(f"Speech time ratio: {results['speech_time_ratio']:.2%}")

print(f"\nPause Statistics:")
print(f"  Number of pauses: {results['num_pauses']}")
print(f"  Mean pause duration: {results['mean_pause_duration']:.3f} seconds")
print(f"  Max pause duration: {results['max_pause_duration']:.3f} seconds")

print(f"\nSpeech Rate:")
print(f"  Segments per minute: {results['speech_rate_spm']:.2f}")
print(f"  Articulation rate: {results['articulation_rate']:.2f}")

print(f"\nEnergy Statistics:")
print(f"  Mean energy: {results['energy_mean_db']:.2f} dB")
print(f"  Energy range: {results['energy_range_db']:.2f} dB")

print(f"\nPitch Statistics:")
print(f"  Mean pitch: {results['pitch_mean_hz']:.2f} Hz")
print(f"  Pitch range: {results['pitch_range_hz']:.2f} Hz")
print(f"  Voiced frame ratio: {results['voiced_frame_ratio']:.2%}")

# Compare two audio files
print("\n\nComparing two audio files...")
from closedwillis.speech import compare_speech

comparison = compare_speech(
    audio_path1='path/to/audio1.wav',
    audio_path2='path/to/audio2.wav'
)

print("\nKey differences:")
for key in ['speech_rate_spm', 'mean_pause_duration', 'pitch_mean_hz']:
    if key in comparison['differences']:
        diff = comparison['differences'][key]
        print(f"  {key}:")
        print(f"    Absolute diff: {diff['absolute_diff']:.3f}")
        print(f"    Percent change: {diff['percent_change']:.2f}%")
