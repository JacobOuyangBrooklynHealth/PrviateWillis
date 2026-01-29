"""
Common utilities shared across ClosedWillis modules.
"""

from closedwillis.commons.file_utils import (
    validate_file_exists,
    get_file_extension,
    ensure_output_dir,
)
from closedwillis.commons.video_utils import (
    load_video,
    extract_frames,
    get_video_properties,
)
from closedwillis.commons.audio_utils import (
    load_audio,
    resample_audio,
    get_audio_duration,
)
from closedwillis.commons.data_utils import (
    normalize_array,
    calculate_statistics,
    smooth_signal,
)

__all__ = [
    "validate_file_exists",
    "get_file_extension",
    "ensure_output_dir",
    "load_video",
    "extract_frames",
    "get_video_properties",
    "load_audio",
    "resample_audio",
    "get_audio_duration",
    "normalize_array",
    "calculate_statistics",
    "smooth_signal",
]
