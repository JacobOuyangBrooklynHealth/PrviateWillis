"""
Example: Audio Transcription

This example demonstrates how to transcribe audio to text.
"""

from closedwillis.transcribe import transcribe_audio, transcribe_with_timestamps

# Basic transcription
print("Transcribing audio...")
results = transcribe_audio(
    audio_path='path/to/audio.wav',
    language='en-US',
    segment_audio=True,
    silence_threshold=-40.0,
    min_silence_duration=0.3,
    output_csv='transcription_segments.csv',
    output_txt='transcription.txt'
)

# Print results
print(f"\nFull Transcription:")
print(results['full_text'])

print(f"\nNumber of segments: {results['num_segments']}")
print(f"Total words: {results['total_words']}")

# Print individual segments
print("\nSegments:")
for i, segment in enumerate(results['segments'][:5], 1):  # First 5 segments
    print(f"\n  Segment {i}:")
    print(f"    Time: {segment['start_time']:.2f}s - {segment['end_time']:.2f}s")
    print(f"    Duration: {segment['duration']:.2f}s")
    print(f"    Text: {segment['text']}")
    print(f"    Confidence: {segment['confidence']:.2f}")

# Transcribe with different languages
print("\n\nTranscribing Spanish audio...")
spanish_results = transcribe_audio(
    audio_path='path/to/spanish_audio.wav',
    language='es-ES'
)
print(f"Spanish transcription: {spanish_results['full_text']}")

# Format with timestamps
print("\n\nGenerating SRT subtitles...")
srt_output = transcribe_with_timestamps(
    audio_path='path/to/audio.wav',
    language='en-US',
    output_format='srt'
)

print("SRT Format (first 200 characters):")
print(srt_output[:200])

# Generate WebVTT format
print("\n\nGenerating WebVTT subtitles...")
vtt_output = transcribe_with_timestamps(
    audio_path='path/to/audio.wav',
    language='en-US',
    output_format='vtt'
)

print("VTT Format (first 200 characters):")
print(vtt_output[:200])

# Save subtitle files
print("\n\nSaving subtitle files...")

with open('subtitles.srt', 'w', encoding='utf-8') as f:
    f.write(srt_output)
print("Saved subtitles.srt")

with open('subtitles.vtt', 'w', encoding='utf-8') as f:
    f.write(vtt_output)
print("Saved subtitles.vtt")

# Text format with timestamps
text_output = transcribe_with_timestamps(
    audio_path='path/to/audio.wav',
    output_format='text'
)

print("\n\nText Format with Timestamps:")
print(text_output)
