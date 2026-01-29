# ClosedWillis API Reference

## Face Module

### `analyze_facial_expressivity(video_path, baseline=None, min_detection_confidence=0.5, output_csv=None)`

Analyze facial expressivity from video.

**Parameters:**
- `video_path` (str | Path): Path to video file
- `baseline` (str | Path | FacialLandmarks, optional): Baseline for comparison
- `min_detection_confidence` (float): Minimum confidence for face detection (default: 0.5)
- `output_csv` (str | Path, optional): Path to save frame-by-frame results

**Returns:**
- Dictionary with:
  - `frame_data`: DataFrame with per-frame measurements
  - `summary`: Dictionary of summary statistics
  - `video_properties`: Video metadata

**Example:**
```python
from closedwillis.face import analyze_facial_expressivity

results = analyze_facial_expressivity('video.mp4', baseline='baseline.mp4')
print(results['summary']['expressivity_score'])
```

### `compare_expressivity(video_path1, video_path2, min_detection_confidence=0.5)`

Compare facial expressivity between two videos.

---

## Speech Module

### `analyze_speech(audio_path, sample_rate=16000, silence_threshold=-40.0, min_silence_duration=0.15, output_csv=None)`

Analyze speech patterns from audio file.

**Parameters:**
- `audio_path` (str | Path): Path to audio file
- `sample_rate` (int): Target sample rate (default: 16000)
- `silence_threshold` (float): Silence threshold in dB (default: -40.0)
- `min_silence_duration` (float): Minimum silence duration in seconds (default: 0.15)
- `output_csv` (str | Path, optional): Path to save results

**Returns:**
- Dictionary with:
  - `duration`: Total audio duration
  - `num_speech_segments`: Number of speech segments
  - `speech_time_ratio`: Ratio of speech to total time
  - `pause statistics`: Mean, std, max, min pause durations
  - `speech_rate`: Segments per minute metrics
  - `energy statistics`: RMS energy metrics
  - `pitch statistics`: Pitch metrics

**Example:**
```python
from closedwillis.speech import analyze_speech

results = analyze_speech('audio.wav')
print(f"Speech rate: {results['speech_rate_spm']} segments/min")
```

### `compare_speech(audio_path1, audio_path2, sample_rate=16000)`

Compare speech patterns between two audio files.

---

## Voice Module

### `analyze_voice(audio_path, sample_rate=16000, output_csv=None)`

Analyze voice characteristics from audio file.

**Parameters:**
- `audio_path` (str | Path): Path to audio file
- `sample_rate` (int): Target sample rate (default: 16000)
- `output_csv` (str | Path, optional): Path to save results

**Returns:**
- Dictionary with:
  - Spectral features: centroid, rolloff, bandwidth, flatness
  - Prosodic features: F0, energy
  - Voice quality: HNR, jitter, shimmer
  - MFCC coefficients (13 coefficients with mean and std)
  - Formant estimates

**Example:**
```python
from closedwillis.voice import analyze_voice

results = analyze_voice('recording.wav')
print(f"Mean F0: {results['f0_mean']} Hz")
print(f"Jitter: {results['jitter']}")
```

### `compare_voice(audio_path1, audio_path2, sample_rate=16000)`

Compare voice characteristics between two audio files.

---

## GPS Module

### `analyze_gps_data(gps_data, lat_col='latitude', lon_col='longitude', time_col='timestamp', min_movement_threshold=0.01, output_csv=None)`

Analyze GPS tracking data and extract mobility metrics.

**Parameters:**
- `gps_data` (DataFrame | str | Path): DataFrame or path to CSV with GPS data
- `lat_col` (str): Name of latitude column (default: 'latitude')
- `lon_col` (str): Name of longitude column (default: 'longitude')
- `time_col` (str): Name of timestamp column (default: 'timestamp')
- `min_movement_threshold` (float): Minimum movement distance in km (default: 0.01)
- `output_csv` (str | Path, optional): Path to save results

**Returns:**
- Dictionary with:
  - Distance metrics: total, mean, max distances
  - Velocity metrics: mean, max velocity
  - Location metrics: center, radius of gyration, activity area
  - Temporal metrics: duration, transitions
  - Movement patterns: movement ratio, segments

**Example:**
```python
from closedwillis.gps import analyze_gps_data

results = analyze_gps_data('gps_data.csv')
print(f"Total distance: {results['total_distance_km']} km")
print(f"Radius of gyration: {results['radius_of_gyration_km']} km")
```

### `compare_gps_patterns(gps_data1, gps_data2, lat_col='latitude', lon_col='longitude', time_col='timestamp')`

Compare GPS patterns between two datasets.

---

## Transcribe Module

### `transcribe_audio(audio_path, language='en-US', segment_audio=True, silence_threshold=-40.0, min_silence_duration=0.3, output_csv=None, output_txt=None)`

Transcribe audio file to text with timestamps.

**Parameters:**
- `audio_path` (str | Path): Path to audio file
- `language` (str): Language code (default: 'en-US')
- `segment_audio` (bool): Whether to segment by silence (default: True)
- `silence_threshold` (float): Silence threshold in dB (default: -40.0)
- `min_silence_duration` (float): Minimum silence duration in seconds (default: 0.3)
- `output_csv` (str | Path, optional): Path to save segment transcriptions
- `output_txt` (str | Path, optional): Path to save full text

**Returns:**
- Dictionary with:
  - `full_text`: Complete transcription
  - `segments`: List of segment transcriptions with timestamps
  - `num_segments`: Number of segments
  - `total_words`: Total word count

**Example:**
```python
from closedwillis.transcribe import transcribe_audio

results = transcribe_audio('audio.wav', language='en-US')
print(results['full_text'])
```

### `transcribe_with_timestamps(audio_path, language='en-US', output_format='srt')`

Transcribe audio and format with timestamps.

**Parameters:**
- `audio_path` (str | Path): Path to audio file
- `language` (str): Language code (default: 'en-US')
- `output_format` (str): Output format - 'srt', 'vtt', or 'text' (default: 'srt')

**Returns:**
- Formatted transcription string

**Example:**
```python
from closedwillis.transcribe import transcribe_with_timestamps

srt_output = transcribe_with_timestamps('audio.wav', output_format='srt')
with open('subtitles.srt', 'w') as f:
    f.write(srt_output)
```

---

## Common Utilities

### File Utils
- `validate_file_exists(file_path)`: Validate that a file exists
- `get_file_extension(file_path)`: Get file extension
- `ensure_output_dir(dir_path)`: Create output directory if needed
- `is_video_file(file_path)`: Check if file is a video
- `is_audio_file(file_path)`: Check if file is audio

### Video Utils
- `load_video(video_path)`: Load video file
- `get_video_properties(video_path)`: Get video metadata
- `extract_frames(video_path, start_frame=0, end_frame=None, step=1)`: Extract frames

### Audio Utils
- `load_audio(audio_path, sr=None, mono=True)`: Load audio file
- `resample_audio(audio, orig_sr, target_sr)`: Resample audio
- `get_audio_duration(audio_path)`: Get audio duration
- `normalize_audio(audio, target_db=-20.0)`: Normalize audio

### Data Utils
- `normalize_array(arr, method='minmax')`: Normalize array
- `calculate_statistics(arr)`: Calculate basic statistics
- `smooth_signal(data, method='gaussian', window_size=5)`: Smooth signal
- `detect_peaks(data, height=None, distance=None)`: Detect peaks
