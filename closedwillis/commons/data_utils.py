"""
Data processing utilities for ClosedWillis.
"""

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d
from typing import Dict, Optional, Union


def normalize_array(arr: np.ndarray, method: str = 'minmax') -> np.ndarray:
    """
    Normalize an array.

    Args:
        arr: Input array
        method: Normalization method ('minmax', 'zscore', or 'l2')

    Returns:
        Normalized array
    """
    if method == 'minmax':
        min_val = np.min(arr)
        max_val = np.max(arr)
        if max_val - min_val == 0:
            return arr
        return (arr - min_val) / (max_val - min_val)

    elif method == 'zscore':
        mean = np.mean(arr)
        std = np.std(arr)
        if std == 0:
            return arr - mean
        return (arr - mean) / std

    elif method == 'l2':
        norm = np.linalg.norm(arr)
        if norm == 0:
            return arr
        return arr / norm

    else:
        raise ValueError(f"Unknown normalization method: {method}")


def calculate_statistics(arr: np.ndarray) -> Dict[str, float]:
    """
    Calculate basic statistics for an array.

    Args:
        arr: Input array

    Returns:
        Dictionary with statistics
    """
    return {
        'mean': float(np.mean(arr)),
        'std': float(np.std(arr)),
        'min': float(np.min(arr)),
        'max': float(np.max(arr)),
        'median': float(np.median(arr)),
        'q25': float(np.percentile(arr, 25)),
        'q75': float(np.percentile(arr, 75)),
    }


def smooth_signal(
    data: np.ndarray,
    method: str = 'gaussian',
    window_size: int = 5,
    sigma: float = 1.0
) -> np.ndarray:
    """
    Smooth a 1D signal.

    Args:
        data: Input signal
        method: Smoothing method ('gaussian', 'moving_average', or 'savgol')
        window_size: Window size for smoothing
        sigma: Sigma for Gaussian smoothing

    Returns:
        Smoothed signal
    """
    if method == 'gaussian':
        return gaussian_filter1d(data, sigma=sigma)

    elif method == 'moving_average':
        kernel = np.ones(window_size) / window_size
        return np.convolve(data, kernel, mode='same')

    elif method == 'savgol':
        # Savitzky-Golay filter
        if window_size % 2 == 0:
            window_size += 1  # Must be odd
        polyorder = min(3, window_size - 1)
        return signal.savgol_filter(data, window_size, polyorder)

    else:
        raise ValueError(f"Unknown smoothing method: {method}")


def calculate_velocity(positions: np.ndarray, time_step: float = 1.0) -> np.ndarray:
    """
    Calculate velocity from position data.

    Args:
        positions: Position array
        time_step: Time between samples

    Returns:
        Velocity array
    """
    return np.gradient(positions, time_step)


def calculate_acceleration(velocities: np.ndarray, time_step: float = 1.0) -> np.ndarray:
    """
    Calculate acceleration from velocity data.

    Args:
        velocities: Velocity array
        time_step: Time between samples

    Returns:
        Acceleration array
    """
    return np.gradient(velocities, time_step)


def detect_peaks(
    data: np.ndarray,
    height: Optional[float] = None,
    distance: Optional[int] = None,
    prominence: Optional[float] = None
) -> np.ndarray:
    """
    Detect peaks in a signal.

    Args:
        data: Input signal
        height: Minimum peak height
        distance: Minimum distance between peaks
        prominence: Minimum peak prominence

    Returns:
        Indices of peaks
    """
    peaks, _ = signal.find_peaks(data, height=height, distance=distance, prominence=prominence)
    return peaks


def calculate_distance(point1: np.ndarray, point2: np.ndarray) -> float:
    """
    Calculate Euclidean distance between two points.

    Args:
        point1: First point
        point2: Second point

    Returns:
        Euclidean distance
    """
    return float(np.linalg.norm(point1 - point2))


def moving_window_stats(
    data: np.ndarray,
    window_size: int,
    stat: str = 'mean'
) -> np.ndarray:
    """
    Calculate statistics over a moving window.

    Args:
        data: Input data
        window_size: Window size
        stat: Statistic to calculate ('mean', 'std', 'min', 'max')

    Returns:
        Array of statistics
    """
    result = np.zeros(len(data) - window_size + 1)

    for i in range(len(result)):
        window = data[i:i + window_size]

        if stat == 'mean':
            result[i] = np.mean(window)
        elif stat == 'std':
            result[i] = np.std(window)
        elif stat == 'min':
            result[i] = np.min(window)
        elif stat == 'max':
            result[i] = np.max(window)
        else:
            raise ValueError(f"Unknown statistic: {stat}")

    return result


def interpolate_missing(data: np.ndarray, missing_value: float = np.nan) -> np.ndarray:
    """
    Interpolate missing values in an array.

    Args:
        data: Input array with missing values
        missing_value: Value representing missing data

    Returns:
        Array with interpolated values
    """
    if np.isnan(missing_value):
        mask = ~np.isnan(data)
    else:
        mask = data != missing_value

    if not np.any(mask):
        return data

    indices = np.arange(len(data))
    return np.interp(indices, indices[mask], data[mask])
