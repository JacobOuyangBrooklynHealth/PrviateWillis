"""
Facial expressivity analysis using landmark tracking.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Union, Optional, Dict, List
from closedwillis.commons.video_utils import load_video, get_video_properties
from closedwillis.commons.data_utils import calculate_statistics, smooth_signal
from closedwillis.face.landmarks import (
    FaceLandmarkDetector,
    FacialLandmarks,
    calculate_eye_aspect_ratio,
    calculate_mouth_aspect_ratio,
    calculate_eyebrow_movement
)


class FacialExpressivityAnalyzer:
    """Analyze facial expressivity from video."""

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5
    ):
        """
        Initialize the analyzer.

        Args:
            min_detection_confidence: Minimum confidence for face detection
            min_tracking_confidence: Minimum confidence for tracking
        """
        self.detector = FaceLandmarkDetector(
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

    def analyze_video(
        self,
        video_path: Union[str, Path],
        baseline_landmarks: Optional[FacialLandmarks] = None
    ) -> Dict:
        """
        Analyze facial expressivity in a video.

        Args:
            video_path: Path to video file
            baseline_landmarks: Optional baseline landmarks for comparison

        Returns:
            Dictionary with analysis results
        """
        cap = load_video(video_path)
        props = get_video_properties(video_path)

        frame_data = []
        landmark_movements = []

        frame_idx = 0
        baseline_set = False
        internal_baseline = None

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Detect landmarks
            landmarks = self.detector.detect(frame)

            if landmarks is None:
                frame_data.append({
                    'frame': frame_idx,
                    'time': frame_idx / props['fps'],
                    'face_detected': False
                })
                frame_idx += 1
                continue

            # Use first frame as baseline if not provided
            if not baseline_set:
                internal_baseline = landmarks
                baseline_set = True

            # Use provided baseline or internal baseline
            baseline = baseline_landmarks if baseline_landmarks is not None else internal_baseline

            # Calculate features
            left_ear = calculate_eye_aspect_ratio(landmarks, 'left')
            right_ear = calculate_eye_aspect_ratio(landmarks, 'right')
            mar = calculate_mouth_aspect_ratio(landmarks)

            # Calculate movement relative to baseline
            if baseline is not None:
                eyebrow_movement = calculate_eyebrow_movement(landmarks, baseline)
                total_movement = self._calculate_total_movement(landmarks, baseline)
            else:
                eyebrow_movement = {'left_eyebrow_movement': 0, 'right_eyebrow_movement': 0, 'avg_eyebrow_movement': 0}
                total_movement = 0

            frame_data.append({
                'frame': frame_idx,
                'time': frame_idx / props['fps'],
                'face_detected': True,
                'left_ear': left_ear,
                'right_ear': right_ear,
                'avg_ear': (left_ear + right_ear) / 2,
                'mar': mar,
                'left_eyebrow_movement': eyebrow_movement['left_eyebrow_movement'],
                'right_eyebrow_movement': eyebrow_movement['right_eyebrow_movement'],
                'avg_eyebrow_movement': eyebrow_movement['avg_eyebrow_movement'],
                'total_movement': total_movement
            })

            landmark_movements.append(total_movement)
            frame_idx += 1

        cap.release()
        self.detector.close()

        # Convert to DataFrame
        df = pd.DataFrame(frame_data)

        # Calculate summary statistics
        summary = self._calculate_summary(df, landmark_movements)

        return {
            'frame_data': df,
            'summary': summary,
            'video_properties': props
        }

    def _calculate_total_movement(
        self,
        current: FacialLandmarks,
        baseline: FacialLandmarks
    ) -> float:
        """Calculate total landmark movement."""
        diff = current.landmarks - baseline.landmarks
        distances = np.linalg.norm(diff, axis=1)
        return float(np.mean(distances))

    def _calculate_summary(self, df: pd.DataFrame, movements: List[float]) -> Dict:
        """Calculate summary statistics."""
        if len(df) == 0:
            return {}

        # Filter frames with detected faces
        detected = df[df['face_detected'] == True]

        if len(detected) == 0:
            return {'detection_rate': 0.0}

        summary = {
            'detection_rate': len(detected) / len(df),
            'total_frames': len(df),
            'detected_frames': len(detected),
        }

        # Calculate statistics for each feature
        features = ['left_ear', 'right_ear', 'avg_ear', 'mar',
                   'left_eyebrow_movement', 'right_eyebrow_movement',
                   'avg_eyebrow_movement', 'total_movement']

        for feature in features:
            if feature in detected.columns:
                values = detected[feature].dropna().values
                if len(values) > 0:
                    stats = calculate_statistics(values)
                    for stat_name, stat_value in stats.items():
                        summary[f'{feature}_{stat_name}'] = stat_value

        # Calculate expressivity score (higher = more expressive)
        if len(movements) > 0:
            movements_array = np.array(movements)
            summary['expressivity_score'] = float(np.mean(movements_array))
            summary['expressivity_variability'] = float(np.std(movements_array))

        return summary


def analyze_facial_expressivity(
    video_path: Union[str, Path],
    baseline: Optional[Union[str, Path, FacialLandmarks]] = None,
    min_detection_confidence: float = 0.5,
    output_csv: Optional[Union[str, Path]] = None
) -> Dict:
    """
    Analyze facial expressivity from video.

    Args:
        video_path: Path to video file
        baseline: Optional baseline (video path or FacialLandmarks object)
        min_detection_confidence: Minimum confidence for face detection
        output_csv: Optional path to save frame-by-frame results

    Returns:
        Dictionary with analysis results including:
        - frame_data: DataFrame with per-frame measurements
        - summary: Dictionary of summary statistics
        - video_properties: Video metadata
    """
    # Process baseline if provided
    baseline_landmarks = None
    if baseline is not None:
        if isinstance(baseline, (str, Path)):
            # Extract baseline from video (use first frame)
            baseline_cap = load_video(baseline)
            ret, baseline_frame = baseline_cap.read()
            baseline_cap.release()

            if ret:
                detector = FaceLandmarkDetector(min_detection_confidence=min_detection_confidence)
                baseline_landmarks = detector.detect(baseline_frame)
                detector.close()
        elif isinstance(baseline, FacialLandmarks):
            baseline_landmarks = baseline

    # Analyze video
    analyzer = FacialExpressivityAnalyzer(
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_detection_confidence
    )

    results = analyzer.analyze_video(video_path, baseline_landmarks)

    # Save to CSV if requested
    if output_csv is not None and 'frame_data' in results:
        results['frame_data'].to_csv(output_csv, index=False)

    return results


def compare_expressivity(
    video_path1: Union[str, Path],
    video_path2: Union[str, Path],
    min_detection_confidence: float = 0.5
) -> Dict:
    """
    Compare facial expressivity between two videos.

    Args:
        video_path1: Path to first video
        video_path2: Path to second video
        min_detection_confidence: Minimum confidence for detection

    Returns:
        Dictionary with comparison results
    """
    results1 = analyze_facial_expressivity(video_path1, min_detection_confidence=min_detection_confidence)
    results2 = analyze_facial_expressivity(video_path2, min_detection_confidence=min_detection_confidence)

    comparison = {
        'video1': video_path1,
        'video2': video_path2,
        'video1_summary': results1['summary'],
        'video2_summary': results2['summary'],
        'differences': {}
    }

    # Calculate differences in key metrics
    for key in results1['summary']:
        if key in results2['summary'] and isinstance(results1['summary'][key], (int, float)):
            diff = results2['summary'][key] - results1['summary'][key]
            pct_change = (diff / results1['summary'][key] * 100) if results1['summary'][key] != 0 else 0
            comparison['differences'][key] = {
                'absolute_diff': diff,
                'percent_change': pct_change
            }

    return comparison
