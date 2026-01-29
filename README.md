# ClosedWillis

A Python library for digital health measurement, providing standardized tools for analyzing facial expressivity, speech patterns, voice characteristics, GPS data, and audio transcription.

## Features

- **Facial Expressivity Analysis**: Measure facial movements and expressions from video
- **Speech Analysis**: Analyze speech patterns including pace, pauses, and prosody
- **Voice Analysis**: Extract voice characteristics and acoustic features
- **GPS Tracking**: Analyze location patterns and mobility metrics
- **Audio Transcription**: Convert speech to text with timestamp alignment

## Installation

```bash
pip install closedwillis
```

## Quick Start

```python
from closedwillis.face import analyze_facial_expressivity
from closedwillis.speech import analyze_speech
from closedwillis.voice import analyze_voice

# Analyze facial expressivity
results = analyze_facial_expressivity('video.mp4', baseline='baseline.mp4')

# Analyze speech
speech_metrics = analyze_speech('audio.wav')

# Analyze voice characteristics
voice_features = analyze_voice('recording.wav')
```

## Modules

- `closedwillis.face` - Facial analysis and expressivity measurement
- `closedwillis.speech` - Speech pattern analysis
- `closedwillis.voice` - Voice characteristic extraction
- `closedwillis.gps` - GPS data analysis
- `closedwillis.transcribe` - Audio transcription
- `closedwillis.commons` - Shared utilities

## Documentation

See the `docs/` directory for detailed documentation on each module.

## License

MIT License

## Requirements

- Python 3.8+
- OpenCV
- MediaPipe
- librosa
- speech_recognition
- numpy
- pandas
