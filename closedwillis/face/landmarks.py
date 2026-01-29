"""
Facial landmark detection using MediaPipe.
"""

import cv2
import numpy as np
import mediapipe as mp
from dataclasses import dataclass
from typing import Optional, List, Dict, Tuple


@dataclass
class FacialLandmarks:
    """Container for facial landmark data."""
    landmarks: np.ndarray  # (468, 3) array of landmark coordinates
    frame_shape: Tuple[int, int]  # (height, width) of the frame
    confidence: float  # Detection confidence

    def get_landmark(self, index: int) -> np.ndarray:
        """Get specific landmark by index."""
        return self.landmarks[index]

    def get_region(self, indices: List[int]) -> np.ndarray:
        """Get multiple landmarks as a region."""
        return self.landmarks[indices]

    def get_distance(self, idx1: int, idx2: int) -> float:
        """Calculate Euclidean distance between two landmarks."""
        p1 = self.landmarks[idx1]
        p2 = self.landmarks[idx2]
        return float(np.linalg.norm(p1 - p2))


class FaceLandmarkDetector:
    """Facial landmark detector using MediaPipe."""

    # Key landmark indices for facial regions
    LEFT_EYE_INDICES = [33, 133, 160, 159, 158, 144, 145, 153]
    RIGHT_EYE_INDICES = [362, 263, 387, 386, 385, 373, 374, 380]
    MOUTH_INDICES = [61, 291, 0, 17, 84, 314, 405, 321]
    EYEBROW_LEFT_INDICES = [70, 63, 105, 66, 107]
    EYEBROW_RIGHT_INDICES = [336, 296, 334, 293, 300]

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5
    ):
        """
        Initialize the face landmark detector.

        Args:
            min_detection_confidence: Minimum confidence for face detection
            min_tracking_confidence: Minimum confidence for landmark tracking
        """
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

    def detect(self, frame: np.ndarray) -> Optional[FacialLandmarks]:
        """
        Detect facial landmarks in a frame.

        Args:
            frame: Input frame (BGR format from OpenCV)

        Returns:
            FacialLandmarks object or None if no face detected
        """
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process the frame
        results = self.face_mesh.process(rgb_frame)

        if not results.multi_face_landmarks:
            return None

        # Get the first face
        face_landmarks = results.multi_face_landmarks[0]

        # Convert to numpy array
        h, w = frame.shape[:2]
        landmarks = np.array([
            [lm.x * w, lm.y * h, lm.z * w]
            for lm in face_landmarks.landmark
        ])

        return FacialLandmarks(
            landmarks=landmarks,
            frame_shape=(h, w),
            confidence=1.0  # MediaPipe doesn't provide per-face confidence
        )

    def detect_batch(self, frames: List[np.ndarray]) -> List[Optional[FacialLandmarks]]:
        """
        Detect landmarks in multiple frames.

        Args:
            frames: List of frames

        Returns:
            List of FacialLandmarks objects (None for frames without faces)
        """
        return [self.detect(frame) for frame in frames]

    def close(self):
        """Release resources."""
        self.face_mesh.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def detect_face_landmarks(
    frame: np.ndarray,
    min_detection_confidence: float = 0.5
) -> Optional[FacialLandmarks]:
    """
    Convenience function to detect facial landmarks in a single frame.

    Args:
        frame: Input frame (BGR format)
        min_detection_confidence: Minimum confidence for detection

    Returns:
        FacialLandmarks object or None if no face detected
    """
    with FaceLandmarkDetector(min_detection_confidence=min_detection_confidence) as detector:
        return detector.detect(frame)


def calculate_eye_aspect_ratio(landmarks: FacialLandmarks, eye: str = 'left') -> float:
    """
    Calculate Eye Aspect Ratio (EAR) for blink detection.

    Args:
        landmarks: Facial landmarks
        eye: 'left' or 'right'

    Returns:
        Eye aspect ratio
    """
    if eye == 'left':
        indices = FaceLandmarkDetector.LEFT_EYE_INDICES
    else:
        indices = FaceLandmarkDetector.RIGHT_EYE_INDICES

    points = landmarks.get_region(indices)

    # Calculate vertical distances
    v1 = np.linalg.norm(points[1] - points[5])
    v2 = np.linalg.norm(points[2] - points[4])

    # Calculate horizontal distance
    h = np.linalg.norm(points[0] - points[3])

    # Calculate EAR
    ear = (v1 + v2) / (2.0 * h) if h > 0 else 0

    return float(ear)


def calculate_mouth_aspect_ratio(landmarks: FacialLandmarks) -> float:
    """
    Calculate Mouth Aspect Ratio (MAR) for mouth opening detection.

    Args:
        landmarks: Facial landmarks

    Returns:
        Mouth aspect ratio
    """
    indices = FaceLandmarkDetector.MOUTH_INDICES
    points = landmarks.get_region(indices)

    # Calculate vertical distance
    v = np.linalg.norm(points[1] - points[7])

    # Calculate horizontal distance
    h = np.linalg.norm(points[0] - points[4])

    # Calculate MAR
    mar = v / h if h > 0 else 0

    return float(mar)


def calculate_eyebrow_movement(
    landmarks: FacialLandmarks,
    baseline_landmarks: FacialLandmarks
) -> Dict[str, float]:
    """
    Calculate eyebrow movement relative to baseline.

    Args:
        landmarks: Current facial landmarks
        baseline_landmarks: Baseline facial landmarks

    Returns:
        Dictionary with left and right eyebrow movements
    """
    # Calculate centroid of eyebrows
    left_current = np.mean(landmarks.get_region(FaceLandmarkDetector.EYEBROW_LEFT_INDICES), axis=0)
    right_current = np.mean(landmarks.get_region(FaceLandmarkDetector.EYEBROW_RIGHT_INDICES), axis=0)

    left_baseline = np.mean(baseline_landmarks.get_region(FaceLandmarkDetector.EYEBROW_LEFT_INDICES), axis=0)
    right_baseline = np.mean(baseline_landmarks.get_region(FaceLandmarkDetector.EYEBROW_RIGHT_INDICES), axis=0)

    # Calculate vertical movement
    left_movement = left_current[1] - left_baseline[1]
    right_movement = right_current[1] - right_baseline[1]

    return {
        'left_eyebrow_movement': float(left_movement),
        'right_eyebrow_movement': float(right_movement),
        'avg_eyebrow_movement': float((left_movement + right_movement) / 2)
    }
