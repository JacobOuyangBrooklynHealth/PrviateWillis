# Quick Start Guide

This guide will help you get started with ClosedWillis in 5 minutes.

## Installation

```bash
pip install closedwillis
```

## Basic Usage

### 1. Facial Expressivity Analysis

Analyze facial movements from video:

```python
from closedwillis.face import analyze_facial_expressivity

# Analyze a video
results = analyze_facial_expressivity('my_video.mp4')

# Print expressivity score
print(f"Expressivity: {results['summary']['expressivity_score']}")

# Save detailed results
results = analyze_facial_expressivity(
    'my_video.mp4',
    output_csv='results.csv'
)
```

### 2. Speech Analysis

Analyze speech patterns:

```python
from closedwillis.speech import analyze_speech

# Analyze audio
results = analyze_speech('audio.wav')

# Print key metrics
print(f"Speech rate: {results['speech_rate_spm']} segments/min")
print(f"Mean pause: {results['mean_pause_duration']:.2f}s")
print(f"Pitch: {results['pitch_mean_hz']:.2f} Hz")
```

### 3. Voice Analysis

Extract voice characteristics:

```python
from closedwillis.voice import analyze_voice

# Analyze voice
results = analyze_voice('recording.wav')

# Print features
print(f"F0: {results['f0_mean']:.2f} Hz")
print(f"Jitter: {results['jitter']:.4f}")
print(f"HNR: {results['hnr_proxy']:.2f} dB")
```

### 4. GPS Analysis

Analyze mobility patterns:

```python
from closedwillis.gps import analyze_gps_data

# Analyze GPS data from CSV
results = analyze_gps_data('gps_data.csv')

# Print mobility metrics
print(f"Total distance: {results['total_distance_km']:.2f} km")
print(f"Radius of gyration: {results['radius_of_gyration_km']:.2f} km")
```

### 5. Audio Transcription

Transcribe audio to text:

```python
from closedwillis.transcribe import transcribe_audio

# Transcribe audio
results = transcribe_audio('audio.wav', language='en-US')

# Print transcription
print(results['full_text'])

# Save as subtitles
from closedwillis.transcribe import transcribe_with_timestamps

srt = transcribe_with_timestamps('audio.wav', output_format='srt')
with open('subtitles.srt', 'w') as f:
    f.write(srt)
```

## Working with Results

All analysis functions return dictionaries with comprehensive results:

```python
# Face analysis
face_results = analyze_facial_expressivity('video.mp4')
print(face_results.keys())
# ['frame_data', 'summary', 'video_properties']

# Access frame-by-frame data
df = face_results['frame_data']
print(df.head())

# Access summary statistics
summary = face_results['summary']
print(f"Detection rate: {summary['detection_rate']:.2%}")
```

## Comparing Measurements

Compare results between two recordings:

```python
from closedwillis.speech import compare_speech

comparison = compare_speech('audio1.wav', 'audio2.wav')

# View differences
for key, diff in comparison['differences'].items():
    print(f"{key}: {diff['percent_change']:.2f}% change")
```

## Saving Results

Save results to CSV for further analysis:

```python
# Save face analysis
analyze_facial_expressivity(
    'video.mp4',
    output_csv='face_results.csv'
)

# Save speech analysis
analyze_speech(
    'audio.wav',
    output_csv='speech_results.csv'
)

# Save voice features
analyze_voice(
    'recording.wav',
    output_csv='voice_features.csv'
)
```

## Data Format Requirements

### Video Files
- Supported formats: MP4, AVI, MOV, MKV, etc.
- Must contain visible faces
- Recommended: 30 FPS, 720p or higher

### Audio Files
- Supported formats: WAV, MP3, FLAC, etc.
- Recommended: 16 kHz sample rate, mono channel
- Clear speech with minimal background noise

### GPS Data
- CSV format with columns: `latitude`, `longitude`, `timestamp`
- Latitude/longitude in decimal degrees
- Timestamp in ISO format or pandas-compatible format

Example GPS CSV:
```csv
timestamp,latitude,longitude
2024-01-01 08:00:00,40.7128,-74.0060
2024-01-01 08:01:00,40.7130,-74.0062
2024-01-01 08:02:00,40.7132,-74.0064
```

## Common Parameters

Most functions share common parameters:

- `output_csv`: Save results to CSV file
- `sample_rate`: Target sample rate for audio (default: 16000)
- `min_detection_confidence`: Confidence threshold for detection (default: 0.5)

## Next Steps

- Check out detailed [examples](../examples/)
- Read the [API Reference](API_REFERENCE.md)
- Learn about advanced features in the documentation

## Getting Help

If you encounter issues:
1. Check the [Installation Guide](INSTALLATION.md)
2. Review the [API Reference](API_REFERENCE.md)
3. Look at [example code](../examples/)
4. Open an issue on GitHub
