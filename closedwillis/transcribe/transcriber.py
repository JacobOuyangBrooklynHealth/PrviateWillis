"""
Audio transcription using speech recognition.
"""

import speech_recognition as sr
import pandas as pd
from pathlib import Path
from typing import Union, Dict, List, Optional
from closedwillis.commons.audio_utils import load_audio, split_audio_by_silence, extract_audio_segment, save_audio
from closedwillis.commons.file_utils import validate_file_exists


class AudioTranscriber:
    """Transcribe audio to text with timestamps."""

    def __init__(
        self,
        language: str = 'en-US',
        silence_threshold: float = -40.0,
        min_silence_duration: float = 0.3
    ):
        """
        Initialize the audio transcriber.

        Args:
            language: Language code for transcription
            silence_threshold: Silence threshold in dB for segment splitting
            min_silence_duration: Minimum silence duration in seconds
        """
        self.language = language
        self.silence_threshold = silence_threshold
        self.min_silence_duration = min_silence_duration
        self.recognizer = sr.Recognizer()

    def transcribe(
        self,
        audio_path: Union[str, Path],
        segment_audio: bool = True
    ) -> Dict:
        """
        Transcribe audio file to text.

        Args:
            audio_path: Path to audio file
            segment_audio: Whether to segment audio by silence

        Returns:
            Dictionary with transcription results
        """
        validate_file_exists(audio_path)

        # Load audio
        audio, sr_rate = load_audio(audio_path, sr=16000)

        if segment_audio:
            # Split by silence
            segments = split_audio_by_silence(
                audio,
                sr_rate,
                min_silence_len=self.min_silence_duration,
                silence_thresh=self.silence_threshold
            )
        else:
            # Use entire audio as one segment
            duration = len(audio) / sr_rate
            segments = [(0, duration)]

        # Transcribe each segment
        transcriptions = []

        for start_time, end_time in segments:
            # Extract segment
            segment_audio = extract_audio_segment(audio, sr_rate, start_time, end_time)

            # Save temporarily for speech_recognition
            import tempfile
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
                tmp_path = tmp_file.name
                save_audio(tmp_path, segment_audio, sr_rate)

            # Transcribe segment
            try:
                text = self._transcribe_segment(tmp_path)
                confidence = 1.0  # Google API doesn't provide confidence
            except sr.UnknownValueError:
                text = ""
                confidence = 0.0
            except sr.RequestError as e:
                text = f"[Error: {e}]"
                confidence = 0.0

            # Clean up temp file
            Path(tmp_path).unlink()

            transcriptions.append({
                'start_time': start_time,
                'end_time': end_time,
                'duration': end_time - start_time,
                'text': text,
                'confidence': confidence
            })

        # Combine results
        full_text = ' '.join([t['text'] for t in transcriptions if t['text']])

        results = {
            'full_text': full_text,
            'segments': transcriptions,
            'num_segments': len(transcriptions),
            'total_words': len(full_text.split()) if full_text else 0
        }

        return results

    def _transcribe_segment(self, audio_path: str) -> str:
        """Transcribe a single audio segment."""
        with sr.AudioFile(audio_path) as source:
            audio_data = self.recognizer.record(source)

        # Use Google Speech Recognition (free)
        text = self.recognizer.recognize_google(
            audio_data,
            language=self.language
        )

        return text


def transcribe_audio(
    audio_path: Union[str, Path],
    language: str = 'en-US',
    segment_audio: bool = True,
    silence_threshold: float = -40.0,
    min_silence_duration: float = 0.3,
    output_csv: Optional[Union[str, Path]] = None,
    output_txt: Optional[Union[str, Path]] = None
) -> Dict:
    """
    Transcribe audio file to text with timestamps.

    Args:
        audio_path: Path to audio file
        language: Language code (e.g., 'en-US', 'es-ES')
        segment_audio: Whether to segment audio by silence
        silence_threshold: Silence threshold in dB
        min_silence_duration: Minimum silence duration in seconds
        output_csv: Optional path to save segment transcriptions as CSV
        output_txt: Optional path to save full text transcription

    Returns:
        Dictionary with transcription results including:
        - full_text: Complete transcription
        - segments: List of segment transcriptions with timestamps
        - num_segments: Number of segments
        - total_words: Total word count
    """
    transcriber = AudioTranscriber(
        language=language,
        silence_threshold=silence_threshold,
        min_silence_duration=min_silence_duration
    )

    results = transcriber.transcribe(audio_path, segment_audio=segment_audio)

    # Save CSV if requested
    if output_csv is not None and 'segments' in results:
        df = pd.DataFrame(results['segments'])
        df.to_csv(output_csv, index=False)

    # Save text if requested
    if output_txt is not None and 'full_text' in results:
        with open(output_txt, 'w', encoding='utf-8') as f:
            f.write(results['full_text'])

    return results


def transcribe_with_timestamps(
    audio_path: Union[str, Path],
    language: str = 'en-US',
    output_format: str = 'srt'
) -> str:
    """
    Transcribe audio and format with timestamps.

    Args:
        audio_path: Path to audio file
        language: Language code
        output_format: Output format ('srt', 'vtt', or 'text')

    Returns:
        Formatted transcription string
    """
    results = transcribe_audio(audio_path, language=language, segment_audio=True)

    if output_format == 'srt':
        return _format_as_srt(results['segments'])
    elif output_format == 'vtt':
        return _format_as_vtt(results['segments'])
    else:
        return _format_as_text(results['segments'])


def _format_as_srt(segments: List[Dict]) -> str:
    """Format transcription as SRT subtitle format."""
    lines = []

    for i, segment in enumerate(segments, 1):
        if not segment['text']:
            continue

        start = _seconds_to_srt_time(segment['start_time'])
        end = _seconds_to_srt_time(segment['end_time'])

        lines.append(f"{i}")
        lines.append(f"{start} --> {end}")
        lines.append(segment['text'])
        lines.append("")

    return '\n'.join(lines)


def _format_as_vtt(segments: List[Dict]) -> str:
    """Format transcription as WebVTT format."""
    lines = ["WEBVTT", ""]

    for segment in segments:
        if not segment['text']:
            continue

        start = _seconds_to_vtt_time(segment['start_time'])
        end = _seconds_to_vtt_time(segment['end_time'])

        lines.append(f"{start} --> {end}")
        lines.append(segment['text'])
        lines.append("")

    return '\n'.join(lines)


def _format_as_text(segments: List[Dict]) -> str:
    """Format transcription as plain text with timestamps."""
    lines = []

    for segment in segments:
        if not segment['text']:
            continue

        timestamp = _seconds_to_readable(segment['start_time'])
        lines.append(f"[{timestamp}] {segment['text']}")

    return '\n'.join(lines)


def _seconds_to_srt_time(seconds: float) -> str:
    """Convert seconds to SRT time format (HH:MM:SS,mmm)."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)

    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _seconds_to_vtt_time(seconds: float) -> str:
    """Convert seconds to WebVTT time format (HH:MM:SS.mmm)."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)

    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def _seconds_to_readable(seconds: float) -> str:
    """Convert seconds to readable time format (MM:SS)."""
    minutes = int(seconds // 60)
    secs = int(seconds % 60)

    return f"{minutes:02d}:{secs:02d}"
