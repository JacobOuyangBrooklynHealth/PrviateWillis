"""
Facial expressivity analysis module for ClosedWillis.

This module provides tools for analyzing facial movements and expressions from video.
"""

from closedwillis.face.expressivity import analyze_facial_expressivity
from closedwillis.face.landmarks import detect_face_landmarks, FacialLandmarks

__all__ = [
    "analyze_facial_expressivity",
    "detect_face_landmarks",
    "FacialLandmarks",
]
