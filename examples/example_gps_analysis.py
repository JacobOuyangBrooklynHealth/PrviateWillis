"""
Example: GPS Analysis

This example demonstrates how to analyze GPS tracking data.
"""

import pandas as pd
from closedwillis.gps import analyze_gps_data

# Example: Load GPS data from CSV
# Expected format: latitude, longitude, timestamp columns
# You can also pass a DataFrame directly

print("Analyzing GPS tracking data...")
results = analyze_gps_data(
    gps_data='path/to/gps_data.csv',
    lat_col='latitude',
    lon_col='longitude',
    time_col='timestamp',
    min_movement_threshold=0.01,  # 10 meters
    output_csv='gps_results.csv'
)

# Print basic statistics
print(f"\nTotal GPS points: {results['total_points']}")
print(f"Tracking duration: {results.get('tracking_duration_hours', 0):.2f} hours")

# Print distance metrics
print("\nDistance Metrics:")
print(f"  Total distance: {results['total_distance_km']:.2f} km")
print(f"  Mean step distance: {results['mean_step_distance_km']:.4f} km")
print(f"  Max step distance: {results['max_step_distance_km']:.4f} km")

# Print velocity metrics
print("\nVelocity Metrics:")
print(f"  Mean velocity: {results.get('mean_velocity_kmh', 0):.2f} km/h")
print(f"  Max velocity: {results.get('max_velocity_kmh', 0):.2f} km/h")
print(f"  Median velocity: {results.get('median_velocity_kmh', 0):.2f} km/h")

# Print location metrics
print("\nLocation Metrics:")
print(f"  Center: ({results.get('center_latitude', 0):.6f}, {results.get('center_longitude', 0):.6f})")
print(f"  Radius of gyration: {results.get('radius_of_gyration_km', 0):.2f} km")
print(f"  Activity area: {results.get('activity_area_km2', 0):.2f} km²")

# Print movement patterns
print("\nMovement Patterns:")
print(f"  Movement ratio: {results.get('movement_ratio', 0):.2%}")
print(f"  Moving segments: {results.get('num_moving_segments', 0)}")
print(f"  Stationary segments: {results.get('num_stationary_segments', 0)}")
print(f"  Transitions: {results.get('num_transitions', 0)}")

# Example: Create sample GPS data
print("\n\nCreating sample GPS data...")
sample_data = pd.DataFrame({
    'timestamp': pd.date_range('2024-01-01 08:00', periods=100, freq='1min'),
    'latitude': [40.7128 + i * 0.001 for i in range(100)],
    'longitude': [-74.0060 + i * 0.001 for i in range(100)]
})

print("Analyzing sample data...")
sample_results = analyze_gps_data(sample_data)
print(f"Total distance in sample: {sample_results['total_distance_km']:.2f} km")

# Compare two GPS datasets
print("\n\nComparing two GPS datasets...")
from closedwillis.gps import compare_gps_patterns

# Create two sample datasets
data1 = pd.DataFrame({
    'timestamp': pd.date_range('2024-01-01', periods=50, freq='1H'),
    'latitude': [40.7128 + i * 0.001 for i in range(50)],
    'longitude': [-74.0060 + i * 0.001 for i in range(50)]
})

data2 = pd.DataFrame({
    'timestamp': pd.date_range('2024-01-02', periods=50, freq='1H'),
    'latitude': [40.7128 + i * 0.002 for i in range(50)],  # More movement
    'longitude': [-74.0060 + i * 0.002 for i in range(50)]
})

comparison = compare_gps_patterns(data1, data2)

print("\nKey differences:")
for key in ['total_distance_km', 'mean_velocity_kmh', 'radius_of_gyration_km']:
    if key in comparison['differences']:
        diff = comparison['differences'][key]
        print(f"  {key}:")
        print(f"    Absolute diff: {diff['absolute_diff']:.4f}")
        print(f"    Percent change: {diff['percent_change']:.2f}%")
