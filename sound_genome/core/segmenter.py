"""
Audio segmentation module.

Creates base segments (2s with 1s hop) which are the atomic units.
Larger windows are computed dynamically by aggregating adjacent base segments.
"""

from typing import List, Tuple
from dataclasses import dataclass

import numpy as np
import librosa

from .constants import (
    BASE_SEGMENT_SEC,
    BASE_HOP_SEC,
    HOP_LENGTH,
    SILENCE_THRESHOLD_DB,
    SILENCE_PERCENTILE,
    WINDOW_SIZES_SEC,
)


@dataclass
class BaseSegmentInfo:
    """Information about a base segment."""
    index: int
    start_sec: float
    end_sec: float
    start_sample: int
    end_sample: int
    is_silent: bool
    rms_mean: float


def compute_silence_threshold(rms: np.ndarray) -> float:
    """
    Compute adaptive silence threshold from RMS distribution.

    Uses the stricter of:
    - SILENCE_THRESHOLD_DB below peak RMS
    - SILENCE_PERCENTILE of positive RMS values

    Args:
        rms: RMS values array

    Returns:
        Silence threshold (linear scale)
    """
    peak_rms = float(np.max(rms))
    if peak_rms < 1e-12:
        return 0.0

    # Absolute floor from dB threshold
    db_thresh = peak_rms * (10.0 ** (SILENCE_THRESHOLD_DB / 20.0))

    # Adaptive floor from percentile
    positive_rms = rms[rms > 1e-12]
    if len(positive_rms) > 0:
        pct_thresh = float(np.percentile(positive_rms, SILENCE_PERCENTILE))
    else:
        pct_thresh = 0.0

    return max(db_thresh, pct_thresh)


def segment_audio(
    y: np.ndarray,
    sr: int,
) -> Tuple[List[BaseSegmentInfo], float]:
    """
    Segment audio into base segments.

    Args:
        y: Audio waveform (mono, normalized)
        sr: Sample rate

    Returns:
        (list of BaseSegmentInfo, silence_threshold used)
    """
    duration_sec = len(y) / sr

    # Compute frame-level RMS for silence detection
    rms = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)[0]

    # Compute silence threshold
    silence_threshold = compute_silence_threshold(rms)

    # Segment parameters
    segment_samples = int(BASE_SEGMENT_SEC * sr)
    hop_samples = int(BASE_HOP_SEC * sr)

    segments: List[BaseSegmentInfo] = []
    idx = 0
    start_sample = 0

    while start_sample + segment_samples <= len(y):
        end_sample = start_sample + segment_samples
        start_sec = start_sample / sr
        end_sec = end_sample / sr

        # Extract segment audio
        segment_audio = y[start_sample:end_sample]

        # Compute segment RMS
        segment_rms = float(np.sqrt(np.mean(segment_audio ** 2)))

        # Check if silent
        is_silent = segment_rms < silence_threshold

        segments.append(BaseSegmentInfo(
            index=idx,
            start_sec=start_sec,
            end_sec=end_sec,
            start_sample=start_sample,
            end_sample=end_sample,
            is_silent=is_silent,
            rms_mean=segment_rms,
        ))

        idx += 1
        start_sample += hop_samples

    return segments, silence_threshold


def get_aggregated_window_indices(
    n_segments: int,
    window_size_sec: float,
) -> List[Tuple[int, int]]:
    """
    Compute which base segments to aggregate for a given window size.

    For example, with BASE_SEGMENT_SEC=2.0 and BASE_HOP_SEC=1.0:
    - window_size_sec=2.0 → each segment alone
    - window_size_sec=4.0 → pairs of overlapping segments
    - window_size_sec=8.0 → groups of 7 overlapping segments

    The key insight: with 1s hop and 2s segments, a 4s window covers
    time [t, t+4] which includes segments starting at t, t+1, t+2, t+3.
    But since each segment is 2s, we need segments starting at t, t+1, t+2
    (segment at t+2 ends at t+4).

    Args:
        n_segments: Total number of base segments
        window_size_sec: Desired window size

    Returns:
        List of (start_index, end_index) tuples (exclusive end)
    """
    if n_segments == 0:
        return []

    # How many base hops fit in the window?
    # Window covers time [0, window_size_sec]
    # Segment i starts at i * BASE_HOP_SEC and ends at i * BASE_HOP_SEC + BASE_SEGMENT_SEC
    # We want segments where start <= window_size_sec - BASE_SEGMENT_SEC
    # i * BASE_HOP_SEC <= window_size_sec - BASE_SEGMENT_SEC
    # i <= (window_size_sec - BASE_SEGMENT_SEC) / BASE_HOP_SEC

    n_segments_in_window = int((window_size_sec - BASE_SEGMENT_SEC) / BASE_HOP_SEC) + 1
    n_segments_in_window = max(1, n_segments_in_window)

    # Generate windows with 1-segment hop (for alignment with base grid)
    windows = []
    for start_idx in range(n_segments - n_segments_in_window + 1):
        end_idx = start_idx + n_segments_in_window
        windows.append((start_idx, end_idx))

    return windows


def get_window_time_bounds(
    segments: List[BaseSegmentInfo],
    start_idx: int,
    end_idx: int,
) -> Tuple[float, float]:
    """
    Get the time bounds of an aggregated window.

    Args:
        segments: List of all base segments
        start_idx: First segment index (inclusive)
        end_idx: Last segment index (exclusive)

    Returns:
        (start_sec, end_sec)
    """
    if end_idx <= start_idx or start_idx >= len(segments):
        return 0.0, 0.0

    start_sec = segments[start_idx].start_sec
    end_sec = segments[min(end_idx - 1, len(segments) - 1)].end_sec

    return start_sec, end_sec
