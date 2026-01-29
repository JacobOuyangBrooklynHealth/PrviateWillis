"""
Audio transcription module for ClosedWillis.

This module provides tools for transcribing audio to text with timestamps.
"""

from closedwillis.transcribe.transcriber import transcribe_audio, AudioTranscriber

__all__ = [
    "transcribe_audio",
    "AudioTranscriber",
]
