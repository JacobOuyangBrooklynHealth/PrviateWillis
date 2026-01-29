"""
GPS data analysis and mobility metrics.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Union, Dict, List, Tuple, Optional
from datetime import datetime, timedelta
from closedwillis.commons.data_utils import calculate_statistics


class GPSAnalyzer:
    """Analyze GPS tracking data and mobility patterns."""

    EARTH_RADIUS_KM = 6371.0

    def __init__(self, min_movement_threshold: float = 0.01):
        """
        Initialize the GPS analyzer.

        Args:
            min_movement_threshold: Minimum movement distance in km to count as movement
        """
        self.min_movement_threshold = min_movement_threshold

    def analyze(
        self,
        gps_data: Union[pd.DataFrame, str, Path],
        lat_col: str = 'latitude',
        lon_col: str = 'longitude',
        time_col: str = 'timestamp'
    ) -> Dict:
        """
        Analyze GPS tracking data.

        Args:
            gps_data: DataFrame or path to CSV with GPS data
            lat_col: Name of latitude column
            lon_col: Name of longitude column
            time_col: Name of timestamp column

        Returns:
            Dictionary with mobility metrics
        """
        # Load data if path provided
        if isinstance(gps_data, (str, Path)):
            df = pd.read_csv(gps_data)
        else:
            df = gps_data.copy()

        # Ensure timestamp is datetime
        if time_col in df.columns:
            df[time_col] = pd.to_datetime(df[time_col])

        # Validate required columns
        if lat_col not in df.columns or lon_col not in df.columns:
            raise ValueError(f"Required columns {lat_col} and {lon_col} not found in data")

        # Sort by time
        if time_col in df.columns:
            df = df.sort_values(time_col)

        # Calculate distances between consecutive points
        distances = self._calculate_distances(
            df[lat_col].values,
            df[lon_col].values
        )

        # Calculate velocities
        velocities = self._calculate_velocities(df, distances, time_col)

        # Identify stationary vs moving periods
        movement_classification = self._classify_movement(distances, velocities)

        # Calculate mobility metrics
        results = {
            'total_points': len(df),
            **self._calculate_distance_metrics(distances),
            **self._calculate_velocity_metrics(velocities),
            **self._calculate_location_metrics(df, lat_col, lon_col),
            **self._calculate_temporal_metrics(df, time_col, movement_classification),
            **self._calculate_movement_patterns(distances, movement_classification)
        }

        return results

    def _calculate_distances(
        self,
        latitudes: np.ndarray,
        longitudes: np.ndarray
    ) -> np.ndarray:
        """Calculate distances between consecutive GPS points using Haversine formula."""
        if len(latitudes) < 2:
            return np.array([])

        distances = []
        for i in range(len(latitudes) - 1):
            dist = self._haversine_distance(
                latitudes[i], longitudes[i],
                latitudes[i + 1], longitudes[i + 1]
            )
            distances.append(dist)

        return np.array(distances)

    def _haversine_distance(
        self,
        lat1: float, lon1: float,
        lat2: float, lon2: float
    ) -> float:
        """Calculate distance between two GPS coordinates using Haversine formula."""
        # Convert to radians
        lat1_rad = np.radians(lat1)
        lat2_rad = np.radians(lat2)
        delta_lat = np.radians(lat2 - lat1)
        delta_lon = np.radians(lon2 - lon1)

        # Haversine formula
        a = np.sin(delta_lat / 2) ** 2 + \
            np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(delta_lon / 2) ** 2
        c = 2 * np.arcsin(np.sqrt(a))

        return self.EARTH_RADIUS_KM * c

    def _calculate_velocities(
        self,
        df: pd.DataFrame,
        distances: np.ndarray,
        time_col: str
    ) -> np.ndarray:
        """Calculate velocities between points."""
        if time_col not in df.columns or len(distances) == 0:
            return np.array([])

        velocities = []
        times = df[time_col].values

        for i in range(len(distances)):
            time_diff = (times[i + 1] - times[i]) / np.timedelta64(1, 'h')  # Convert to hours

            if time_diff > 0:
                velocity = distances[i] / time_diff  # km/h
                velocities.append(velocity)
            else:
                velocities.append(0)

        return np.array(velocities)

    def _classify_movement(
        self,
        distances: np.ndarray,
        velocities: np.ndarray
    ) -> np.ndarray:
        """Classify each segment as stationary or moving."""
        if len(distances) == 0:
            return np.array([])

        # Classify based on distance threshold
        moving = distances > self.min_movement_threshold

        return moving.astype(int)  # 1 = moving, 0 = stationary

    def _calculate_distance_metrics(self, distances: np.ndarray) -> Dict:
        """Calculate distance-based metrics."""
        if len(distances) == 0:
            return {
                'total_distance_km': 0.0,
                'mean_step_distance_km': 0.0,
                'max_step_distance_km': 0.0
            }

        stats = calculate_statistics(distances)

        return {
            'total_distance_km': float(np.sum(distances)),
            'mean_step_distance_km': stats['mean'],
            'std_step_distance_km': stats['std'],
            'max_step_distance_km': stats['max'],
            'min_step_distance_km': stats['min']
        }

    def _calculate_velocity_metrics(self, velocities: np.ndarray) -> Dict:
        """Calculate velocity-based metrics."""
        if len(velocities) == 0:
            return {
                'mean_velocity_kmh': 0.0,
                'max_velocity_kmh': 0.0
            }

        stats = calculate_statistics(velocities)

        return {
            'mean_velocity_kmh': stats['mean'],
            'std_velocity_kmh': stats['std'],
            'max_velocity_kmh': stats['max'],
            'median_velocity_kmh': stats['median']
        }

    def _calculate_location_metrics(
        self,
        df: pd.DataFrame,
        lat_col: str,
        lon_col: str
    ) -> Dict:
        """Calculate location-based metrics."""
        lats = df[lat_col].values
        lons = df[lon_col].values

        if len(lats) == 0:
            return {}

        # Calculate center of activity
        center_lat = np.mean(lats)
        center_lon = np.mean(lons)

        # Calculate radius of gyration (average distance from center)
        distances_from_center = []
        for lat, lon in zip(lats, lons):
            dist = self._haversine_distance(center_lat, center_lon, lat, lon)
            distances_from_center.append(dist)

        radius_of_gyration = np.mean(distances_from_center)

        # Calculate convex hull area (approximate)
        lat_range = np.max(lats) - np.min(lats)
        lon_range = np.max(lons) - np.min(lons)

        # Approximate area in km^2 (rough estimate)
        km_per_degree_lat = 111.0
        km_per_degree_lon = 111.0 * np.cos(np.radians(center_lat))
        area = lat_range * km_per_degree_lat * lon_range * km_per_degree_lon

        return {
            'center_latitude': center_lat,
            'center_longitude': center_lon,
            'radius_of_gyration_km': radius_of_gyration,
            'activity_area_km2': area,
            'latitude_range': lat_range,
            'longitude_range': lon_range
        }

    def _calculate_temporal_metrics(
        self,
        df: pd.DataFrame,
        time_col: str,
        movement_classification: np.ndarray
    ) -> Dict:
        """Calculate time-based metrics."""
        if time_col not in df.columns or len(df) < 2:
            return {}

        times = df[time_col].values
        duration = (times[-1] - times[0]) / np.timedelta64(1, 'h')  # hours

        # Count transitions between stationary and moving
        if len(movement_classification) > 0:
            transitions = np.sum(np.abs(np.diff(movement_classification)))
        else:
            transitions = 0

        return {
            'tracking_duration_hours': float(duration),
            'start_time': str(times[0]),
            'end_time': str(times[-1]),
            'num_transitions': int(transitions)
        }

    def _calculate_movement_patterns(
        self,
        distances: np.ndarray,
        movement_classification: np.ndarray
    ) -> Dict:
        """Calculate movement pattern metrics."""
        if len(movement_classification) == 0:
            return {
                'movement_ratio': 0.0,
                'num_moving_segments': 0,
                'num_stationary_segments': 0
            }

        num_moving = np.sum(movement_classification)
        num_stationary = len(movement_classification) - num_moving

        # Calculate distance during movement
        moving_distances = distances[movement_classification == 1]
        distance_during_movement = np.sum(moving_distances) if len(moving_distances) > 0 else 0

        return {
            'movement_ratio': float(num_moving / len(movement_classification)),
            'num_moving_segments': int(num_moving),
            'num_stationary_segments': int(num_stationary),
            'distance_during_movement_km': float(distance_during_movement)
        }


def analyze_gps_data(
    gps_data: Union[pd.DataFrame, str, Path],
    lat_col: str = 'latitude',
    lon_col: str = 'longitude',
    time_col: str = 'timestamp',
    min_movement_threshold: float = 0.01,
    output_csv: Optional[Union[str, Path]] = None
) -> Dict:
    """
    Analyze GPS tracking data and extract mobility metrics.

    Args:
        gps_data: DataFrame or path to CSV with GPS data
        lat_col: Name of latitude column
        lon_col: Name of longitude column
        time_col: Name of timestamp column
        min_movement_threshold: Minimum movement distance in km
        output_csv: Optional path to save results

    Returns:
        Dictionary with mobility metrics including:
        - Distance metrics: total, mean, max distances
        - Velocity metrics: mean, max velocity
        - Location metrics: center, radius of gyration, activity area
        - Temporal metrics: duration, transitions
        - Movement patterns: movement ratio, segments
    """
    analyzer = GPSAnalyzer(min_movement_threshold=min_movement_threshold)
    results = analyzer.analyze(gps_data, lat_col, lon_col, time_col)

    # Save to CSV if requested
    if output_csv is not None:
        # Filter out non-serializable values
        csv_data = {k: v for k, v in results.items()
                   if isinstance(v, (int, float, str, bool))}
        df = pd.DataFrame([csv_data])
        df.to_csv(output_csv, index=False)

    return results


def compare_gps_patterns(
    gps_data1: Union[pd.DataFrame, str, Path],
    gps_data2: Union[pd.DataFrame, str, Path],
    lat_col: str = 'latitude',
    lon_col: str = 'longitude',
    time_col: str = 'timestamp'
) -> Dict:
    """
    Compare GPS patterns between two datasets.

    Args:
        gps_data1: First GPS dataset
        gps_data2: Second GPS dataset
        lat_col: Name of latitude column
        lon_col: Name of longitude column
        time_col: Name of timestamp column

    Returns:
        Dictionary with comparison results
    """
    results1 = analyze_gps_data(gps_data1, lat_col, lon_col, time_col)
    results2 = analyze_gps_data(gps_data2, lat_col, lon_col, time_col)

    comparison = {
        'dataset1_results': results1,
        'dataset2_results': results2,
        'differences': {}
    }

    # Calculate differences in numeric metrics
    for key in results1:
        if isinstance(results1[key], (int, float)) and key in results2:
            diff = results2[key] - results1[key]
            pct_change = (diff / results1[key] * 100) if results1[key] != 0 else 0
            comparison['differences'][key] = {
                'absolute_diff': diff,
                'percent_change': pct_change
            }

    return comparison
