"""
ClosedWillis - A Python library for digital health measurement.

This library provides tools for analyzing:
- Facial expressivity from video
- Speech patterns and characteristics
- Voice acoustic features
- GPS location data
- Audio transcription
"""

__version__ = "0.1.0"
__author__ = "ClosedWillis Team"

from closedwillis.face import analyze_facial_expressivity
from closedwillis.speech import analyze_speech
from closedwillis.voice import analyze_voice
from closedwillis.gps import analyze_gps_data
from closedwillis.transcribe import transcribe_audio

__all__ = [
    "analyze_facial_expressivity",
    "analyze_speech",
    "analyze_voice",
    "analyze_gps_data",
    "transcribe_audio",
]
