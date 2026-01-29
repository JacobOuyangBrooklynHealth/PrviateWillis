"""
Example: Facial Expressivity Analysis

This example demonstrates how to analyze facial expressivity from video.
"""

from closedwillis.face import analyze_facial_expressivity

# Basic usage
print("Analyzing facial expressivity...")
results = analyze_facial_expressivity(
    video_path='path/to/video.mp4',
    baseline='path/to/baseline.mp4',  # Optional baseline video
    min_detection_confidence=0.5,
    output_csv='expressivity_results.csv'  # Save frame-by-frame data
)

# Print summary statistics
print("\nSummary Statistics:")
for key, value in results['summary'].items():
    print(f"  {key}: {value}")

# Access frame-by-frame data
print(f"\nTotal frames analyzed: {len(results['frame_data'])}")
print(f"Detection rate: {results['summary']['detection_rate']:.2%}")

# Video properties
print(f"\nVideo Properties:")
print(f"  Duration: {results['video_properties']['duration']:.2f} seconds")
print(f"  FPS: {results['video_properties']['fps']:.2f}")
print(f"  Resolution: {results['video_properties']['width']}x{results['video_properties']['height']}")

# Compare two videos
print("\n\nComparing two videos...")
from closedwillis.face import compare_expressivity

comparison = compare_expressivity(
    video_path1='path/to/video1.mp4',
    video_path2='path/to/video2.mp4'
)

print("Expressivity score difference:")
if 'expressivity_score' in comparison['differences']:
    diff = comparison['differences']['expressivity_score']
    print(f"  Absolute: {diff['absolute_diff']:.4f}")
    print(f"  Percent: {diff['percent_change']:.2f}%")
