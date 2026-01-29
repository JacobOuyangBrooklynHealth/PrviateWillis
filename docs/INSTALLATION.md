# Installation Guide

## Requirements

- Python 3.8 or higher
- pip package manager

## Basic Installation

Install ClosedWillis using pip:

```bash
pip install closedwillis
```

## Installation from Source

If you want to install from source:

```bash
git clone https://github.com/yourusername/closedwillis.git
cd closedwillis
pip install -e .
```

## Dependencies

ClosedWillis will automatically install the following dependencies:

- **numpy** (≥1.21.0): Numerical computing
- **pandas** (≥1.3.0): Data manipulation
- **opencv-python** (≥4.5.0): Video processing
- **mediapipe** (≥0.10.0): Facial landmark detection
- **librosa** (≥0.9.0): Audio analysis
- **soundfile** (≥0.11.0): Audio file I/O
- **scipy** (≥1.7.0): Scientific computing
- **scikit-learn** (≥1.0.0): Machine learning utilities
- **speechrecognition** (≥3.10.0): Speech-to-text
- **pydub** (≥0.25.0): Audio manipulation
- **pillow** (≥9.0.0): Image processing

## Development Installation

For development, install with development dependencies:

```bash
pip install -e ".[dev]"
```

This includes:
- pytest (testing)
- pytest-cov (code coverage)
- black (code formatting)
- flake8 (linting)
- mypy (type checking)

## Platform-Specific Notes

### macOS

On macOS, you may need to install some system dependencies:

```bash
brew install portaudio
pip install pyaudio
```

### Linux

On Linux (Ubuntu/Debian), install these system packages:

```bash
sudo apt-get update
sudo apt-get install python3-dev portaudio19-dev
pip install pyaudio
```

### Windows

On Windows, you may need to install Visual C++ redistributables for some audio processing libraries.

## Verifying Installation

To verify your installation, run:

```python
import closedwillis
print(closedwillis.__version__)

# Test imports
from closedwillis.face import analyze_facial_expressivity
from closedwillis.speech import analyze_speech
from closedwillis.voice import analyze_voice
from closedwillis.gps import analyze_gps_data
from closedwillis.transcribe import transcribe_audio

print("ClosedWillis installed successfully!")
```

## Troubleshooting

### Issue: MediaPipe installation fails

Try installing MediaPipe separately:
```bash
pip install mediapipe --no-cache-dir
```

### Issue: librosa or soundfile errors

Ensure you have the latest version:
```bash
pip install --upgrade librosa soundfile
```

### Issue: OpenCV import errors

Try installing the headless version:
```bash
pip uninstall opencv-python
pip install opencv-python-headless
```

### Issue: Speech recognition not working

Make sure you have an active internet connection, as the default Google Speech Recognition API requires internet access.

## Optional Components

### GPU Acceleration

For GPU-accelerated processing (if you have an NVIDIA GPU):

```bash
pip install tensorflow-gpu
```

### Alternative Speech Recognition Engines

For offline speech recognition, you can install additional engines:

```bash
# Sphinx (offline)
pip install pocketsphinx

# Vosk (offline)
pip install vosk
```

## Next Steps

After installation, check out:
- [Quick Start Guide](QUICKSTART.md)
- [API Reference](API_REFERENCE.md)
- [Examples](../examples/)
