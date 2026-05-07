"""
Constellation fingerprint generation (Shazam-like).

This module generates spectral peak constellation hashes that are:
- Robust to compression, EQ, and noise
- Efficient for large-scale candidate retrieval
- Proven at web-scale (Shazam architecture)

INVARIANT: The hash generation algorithm must not change without incrementing
the fingerprint version. Any change would invalidate all stored hashes.

Hash format (32-bit):
  bits 0-9:   f1 (anchor frequency bin, 0-1023)
  bits 10-19: f2 (target frequency bin, 0-1023)
  bits 20-31: delta_t (time delta in frames, 0-4095)
"""

from typing import List, Tuple
import numpy as np
import librosa

from .constants import (
    TARGET_SR,
    CONSTELLATION_N_FFT,
    CONSTELLATION_HOP,
    PEAK_NEIGHBORHOOD_SIZE,
    PEAK_MIN_AMPLITUDE_DB,
    PEAK_MAX_PEAKS_PER_FRAME,
    HASH_FAN_OUT,
    HASH_TARGET_T_MIN,
    HASH_TARGET_T_MAX,
    HASH_TARGET_F_RANGE,
)


def compute_spectrogram(y: np.ndarray, sr: int) -> Tuple[np.ndarray, float]:
    """
    Compute log-magnitude spectrogram for constellation extraction.

    Args:
        y: Audio waveform (mono)
        sr: Sample rate

    Returns:
        (spectrogram in dB, frame_duration in seconds)
    """
    # STFT
    S = np.abs(librosa.stft(y, n_fft=CONSTELLATION_N_FFT, hop_length=CONSTELLATION_HOP))

    # Convert to dB
    S_db = librosa.amplitude_to_db(S, ref=np.max)

    frame_duration = CONSTELLATION_HOP / sr

    return S_db, frame_duration


def find_peaks(S_db: np.ndarray) -> List[Tuple[int, int, float]]:
    """
    Find spectral peaks using local maximum detection.

    A peak is a point that is:
    1. Greater than all neighbors in a local region
    2. Above the minimum amplitude threshold

    Args:
        S_db: Log-magnitude spectrogram (n_freq, n_frames)

    Returns:
        List of (time_frame, freq_bin, amplitude_db)
    """
    n_freq, n_frames = S_db.shape
    peaks = []

    # Pad for boundary handling
    half_n = PEAK_NEIGHBORHOOD_SIZE // 2

    for t in range(n_frames):
        frame_peaks = []

        for f in range(n_freq):
            if S_db[f, t] < PEAK_MIN_AMPLITUDE_DB:
                continue

            # Check local maximum
            is_peak = True

            for dt in range(-half_n, half_n + 1):
                for df in range(-half_n, half_n + 1):
                    if dt == 0 and df == 0:
                        continue

                    t2 = t + dt
                    f2 = f + df

                    if 0 <= t2 < n_frames and 0 <= f2 < n_freq:
                        if S_db[f2, t2] > S_db[f, t]:
                            is_peak = False
                            break
                    # Boundary pixels are not considered greater

                if not is_peak:
                    break

            if is_peak:
                frame_peaks.append((t, f, S_db[f, t]))

        # Keep only top peaks per frame
        frame_peaks.sort(key=lambda x: -x[2])
        peaks.extend(frame_peaks[:PEAK_MAX_PEAKS_PER_FRAME])

    return peaks


def generate_hashes(
    peaks: List[Tuple[int, int, float]],
    frame_duration_sec: float,
) -> List[Tuple[int, int]]:
    """
    Generate constellation hashes from peaks.

    For each anchor peak, create hashes by pairing with target peaks
    in a forward time-frequency region (fan-out).

    Hash = (f1, f2, delta_t) packed into 32 bits.

    Args:
        peaks: List of (time_frame, freq_bin, amplitude_db)
        frame_duration_sec: Duration of each frame in seconds

    Returns:
        List of (time_offset_ms, hash_value)
    """
    if len(peaks) < 2:
        return []

    # Sort peaks by time
    peaks_sorted = sorted(peaks, key=lambda x: x[0])

    hashes = []

    for i, (t1, f1, _) in enumerate(peaks_sorted):
        # Count targets found for this anchor
        targets_found = 0

        for j in range(i + 1, len(peaks_sorted)):
            if targets_found >= HASH_FAN_OUT:
                break

            t2, f2, _ = peaks_sorted[j]
            delta_t = t2 - t1

            # Check time bounds
            if delta_t < HASH_TARGET_T_MIN:
                continue
            if delta_t > HASH_TARGET_T_MAX:
                break  # Sorted by time, so no more valid targets

            # Check frequency bounds
            if abs(f2 - f1) > HASH_TARGET_F_RANGE:
                continue

            # Pack hash: f1 (10 bits) | f2 (10 bits) | delta_t (12 bits)
            # Clamp values to bit ranges
            f1_clamped = min(f1, 1023)
            f2_clamped = min(f2, 1023)
            dt_clamped = min(delta_t, 4095)

            hash_value = (f1_clamped & 0x3FF) | ((f2_clamped & 0x3FF) << 10) | ((dt_clamped & 0xFFF) << 20)

            # Time offset in milliseconds (from segment start)
            time_offset_ms = int(t1 * frame_duration_sec * 1000)

            hashes.append((time_offset_ms, hash_value))
            targets_found += 1

    return hashes


def unpack_hash(hash_value: int) -> Tuple[int, int, int]:
    """
    Unpack a hash value into its components.

    Args:
        hash_value: 32-bit hash

    Returns:
        (f1, f2, delta_t)
    """
    f1 = hash_value & 0x3FF
    f2 = (hash_value >> 10) & 0x3FF
    delta_t = (hash_value >> 20) & 0xFFF
    return f1, f2, delta_t


def generate_segment_fingerprint(
    y: np.ndarray,
    sr: int,
    segment_start_sec: float,
) -> List[Tuple[int, int]]:
    """
    Generate constellation fingerprint for an audio segment.

    Args:
        y: Audio waveform for the segment
        sr: Sample rate
        segment_start_sec: Start time of segment (for absolute timestamps)

    Returns:
        List of (time_offset_ms, hash_value) relative to segment start
    """
    if len(y) < CONSTELLATION_N_FFT:
        return []

    # Compute spectrogram
    S_db, frame_duration = compute_spectrogram(y, sr)

    # Find peaks
    peaks = find_peaks(S_db)

    # Generate hashes
    hashes = generate_hashes(peaks, frame_duration)

    return hashes


def fingerprint_audio(
    y: np.ndarray,
    sr: int,
    segment_boundaries: List[Tuple[float, float]],
) -> List[List[Tuple[int, int]]]:
    """
    Generate fingerprints for all segments in a track.

    Args:
        y: Full audio waveform
        sr: Sample rate
        segment_boundaries: List of (start_sec, end_sec) for each segment

    Returns:
        List of fingerprints (one per segment), each being a list of (time_offset_ms, hash_value)
    """
    fingerprints = []

    for start_sec, end_sec in segment_boundaries:
        start_sample = int(start_sec * sr)
        end_sample = int(end_sec * sr)

        segment_audio = y[start_sample:end_sample]

        fp = generate_segment_fingerprint(segment_audio, sr, start_sec)
        fingerprints.append(fp)

    return fingerprints
