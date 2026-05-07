"""
Audio loading and preprocessing.

This module handles all audio I/O and normalization. The preprocessing
pipeline is deterministic: same input file yields identical output.
"""

import hashlib
from pathlib import Path
from typing import Tuple

import numpy as np
import librosa

from .constants import TARGET_SR, TARGET_PEAK_DB


def compute_file_hash(file_path: str) -> str:
    """Compute SHA256 hash of file contents."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def load_audio(file_path: str) -> Tuple[np.ndarray, int, float]:
    """
    Load and preprocess an audio file.

    Preprocessing:
    1. Load with librosa (handles mp3, wav, flac, etc.)
    2. Convert to mono
    3. Resample to TARGET_SR (22050 Hz)
    4. Peak-normalize to TARGET_PEAK_DB (-1 dBFS)

    Args:
        file_path: Path to audio file

    Returns:
        (waveform, sample_rate, duration_sec)

    Raises:
        RuntimeError: If file cannot be loaded or is empty
    """
    path = Path(file_path)
    if not path.exists():
        raise RuntimeError(f"Audio file not found: {file_path}")

    try:
        y, sr = librosa.load(file_path, sr=TARGET_SR, mono=True)
    except Exception as exc:
        raise RuntimeError(f"Failed to load audio file '{file_path}': {exc}") from exc

    if len(y) == 0:
        raise RuntimeError(f"Audio file '{file_path}' contains no samples.")

    # Peak normalization
    peak = np.max(np.abs(y))
    if peak > 1e-10:
        target_peak = 10.0 ** (TARGET_PEAK_DB / 20.0)
        y = y * (target_peak / peak)

    duration = float(len(y)) / sr

    return y, sr, duration


def validate_audio(y: np.ndarray, sr: int, min_duration_sec: float = 1.0) -> bool:
    """
    Validate that audio meets minimum requirements.

    Args:
        y: Audio waveform
        sr: Sample rate
        min_duration_sec: Minimum duration in seconds

    Returns:
        True if valid, False otherwise
    """
    if len(y) == 0:
        return False

    duration = len(y) / sr
    if duration < min_duration_sec:
        return False

    # Check for all-silence
    if np.max(np.abs(y)) < 1e-10:
        return False

    return True
