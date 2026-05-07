#!/usr/bin/env python3
"""
Audio Similarity Comparison Tool
=================================
Compares two local audio files based on four measurable acoustic primitives:
  - Pitch      (frequency behavior: chroma features)
  - Time/Rhythm (temporal patterns: tempo, onsets, autocorrelation)
  - Loudness    (amplitude dynamics: RMS energy, dynamic range)
  - Timbre      (spectral color: MFCCs, spectral shape descriptors)

Produces a JSON report containing:
  - Full-song similarity scores (overall + per-category, normalized 0.0-1.0)
  - Automatically discovered matching segments with timestamps
  - Debug/trace information

No genre labels, artist metadata, structural labels, or lyrics are used.

Dependencies:
    pip install numpy scipy librosa soundfile

Usage:
    python audio_compare.py <song_a_path> <song_b_path> [-o output.json]
"""

import sys
import json
import argparse
import warnings
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import librosa

# =============================================================================
# INTERNAL CONSTANTS — not user-configurable
# =============================================================================

TARGET_SR: int = 22050
HOP_LENGTH: int = 512
N_FFT: int = 2048
N_MFCC: int = 13
N_CHROMA: int = 12
RHYTHM_FP_LENGTH: int = 20
ENERGY_ENVELOPE_LENGTH: int = 20

# Segment analysis
SEGMENT_WINDOW_SIZES_SEC: List[float] = [2.0, 4.0, 8.0]
SEGMENT_HOP_RATIO: float = 0.5

# Silence detection
SILENCE_THRESHOLD_DB: float = -60.0
SILENCE_PERCENTILE: float = 5.0

# Merging — offset-lane parameters derived from segment hop
# MERGE_LANE_WIDTH_FACTOR: lane_width = min_window_size * SEGMENT_HOP_RATIO * this factor
MERGE_LANE_WIDTH_FACTOR: float = 1.0
MERGE_GAP_TOLERANCE_SEC: float = 1.0
MIN_MATCH_DURATION_SEC: float = 1.5

# Category weights for overall score
WEIGHT_PITCH: float = 0.30
WEIGHT_TIME: float = 0.20
WEIGHT_LOUDNESS: float = 0.15
WEIGHT_TIMBRE: float = 0.35

# Sub-feature weights within categories
# Pitch
W_CHROMA_MEAN: float = 0.65
W_CHROMA_STD: float = 0.35
# Time
W_TEMPO: float = 0.35
W_ONSET_RATE: float = 0.30
W_RHYTHM_FP: float = 0.35
# Loudness
W_RMS_MEAN: float = 0.25
W_RMS_STD: float = 0.15
W_DYNAMIC_RANGE: float = 0.20
W_ENERGY_ENV: float = 0.40
# Timbre
W_SC_MEAN: float = 0.12
W_SB_MEAN: float = 0.08
W_SF_MEAN: float = 0.05
W_MFCC_MEAN: float = 0.45
W_MFCC_STD: float = 0.30


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D vectors, clamped to [0, 1].

    Returns 0.0 if either vector has near-zero norm (avoids division by zero).
    Negative cosine values are clamped to 0 because anti-correlated acoustic
    feature vectors do not represent "similarity" in this context.
    """
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} vs {len(b)}")
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a < 1e-12 or norm_b < 1e-12:
        return 0.0
    return float(np.clip(np.dot(a, b) / (norm_a * norm_b), 0.0, 1.0))


def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity matrix between rows of A and rows of B.

    Args:
        A: (n_a, d) feature matrix.
        B: (n_b, d) feature matrix.

    Returns:
        (n_a, n_b) similarity matrix with values clamped to [0, 1].
    """
    norms_a = np.linalg.norm(A, axis=1, keepdims=True)
    norms_b = np.linalg.norm(B, axis=1, keepdims=True)
    norms_a = np.maximum(norms_a, 1e-12)
    norms_b = np.maximum(norms_b, 1e-12)
    sim = (A / norms_a) @ (B / norms_b).T
    return np.clip(sim, 0.0, 1.0)


def scalar_sim(a: float, b: float) -> float:
    """Similarity between two non-negative scalars, normalized to [0, 1].

    Returns 1.0 when both values are effectively zero.
    """
    max_val = max(abs(a), abs(b))
    if max_val < 1e-12:
        return 1.0
    return float(1.0 - abs(a - b) / max_val)


def scalar_sim_matrix(a_vec: np.ndarray, b_vec: np.ndarray) -> np.ndarray:
    """Pairwise scalar similarity matrix.

    Args:
        a_vec: (n_a,) values.
        b_vec: (n_b,) values.

    Returns:
        (n_a, n_b) similarity matrix.
    """
    a = np.abs(a_vec[:, None].astype(np.float64))
    b = np.abs(b_vec[None, :].astype(np.float64))
    max_val = np.maximum(a, b)
    max_val = np.maximum(max_val, 1e-12)
    return 1.0 - np.abs(a - b) / max_val


def tempo_sim(t1: float, t2: float) -> float:
    """Tempo similarity with octave-ambiguity handling.

    Checks 1:1, 2:1, and 1:2 tempo ratios to handle the common case where
    beat trackers disagree on metrical level (e.g. 60 vs 120 BPM).
    """
    if t1 <= 0 or t2 <= 0:
        return 0.0
    ratios = [t1 / t2, (2.0 * t1) / t2, t1 / (2.0 * t2)]
    sims = [max(0.0, 1.0 - abs(r - 1.0)) for r in ratios]
    return float(max(sims))


def tempo_sim_matrix(tempos_a: np.ndarray, tempos_b: np.ndarray) -> np.ndarray:
    """Pairwise tempo similarity matrix with octave-ambiguity handling.

    Args:
        tempos_a: (n_a,) tempo values.
        tempos_b: (n_b,) tempo values.

    Returns:
        (n_a, n_b) similarity matrix.
    """
    ta = tempos_a[:, None].astype(np.float64)
    tb = tempos_b[None, :].astype(np.float64)
    valid = (ta > 0) & (tb > 0)
    tb_safe = np.maximum(tb, 1e-10)
    ta_safe = np.maximum(ta, 1e-10)

    r1 = np.where(valid, ta / tb_safe, 0.0)
    r2 = np.where(valid, (2.0 * ta) / tb_safe, 0.0)
    r3 = np.where(valid, ta / (2.0 * tb_safe), 0.0)

    s1 = np.maximum(0.0, 1.0 - np.abs(r1 - 1.0))
    s2 = np.maximum(0.0, 1.0 - np.abs(r2 - 1.0))
    s3 = np.maximum(0.0, 1.0 - np.abs(r3 - 1.0))

    return np.where(valid, np.maximum(s1, np.maximum(s2, s3)), 0.0)


def resample_vector(v: np.ndarray, target_length: int) -> np.ndarray:
    """Resample a 1-D vector to *target_length* via linear interpolation."""
    v = np.asarray(v, dtype=np.float64).ravel()
    if len(v) == 0:
        return np.zeros(target_length, dtype=np.float64)
    if len(v) == target_length:
        return v.copy()
    x_old = np.linspace(0.0, 1.0, len(v))
    x_new = np.linspace(0.0, 1.0, target_length)
    return np.interp(x_new, x_old, v)


# =============================================================================
# FRAME-LEVEL FEATURE EXTRACTION
# =============================================================================

@dataclass
class FrameFeatures:
    """Frame-level features computed over an entire song."""
    chroma: np.ndarray            # (12, n_frames)
    mfcc: np.ndarray              # (N_MFCC, n_frames)
    rms: np.ndarray               # (n_frames,)
    spectral_centroid: np.ndarray  # (n_frames,)
    spectral_bandwidth: np.ndarray # (n_frames,)
    spectral_flatness: np.ndarray  # (n_frames,)
    onset_strength: np.ndarray     # (n_frames,)
    tempo: float                   # BPM estimate for full song
    onset_times: np.ndarray        # onset event times in seconds
    duration: float                # song duration in seconds
    sr: int
    hop_length: int
    n_frames: int


def load_and_preprocess(path: str) -> Tuple[np.ndarray, int]:
    """Load an audio file, convert to mono, resample to TARGET_SR, peak-normalize.

    Raises RuntimeError with a descriptive message on load failure.
    """
    try:
        y, sr = librosa.load(path, sr=TARGET_SR, mono=True)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load audio file '{path}': {exc}"
        ) from exc

    if len(y) == 0:
        raise RuntimeError(f"Audio file '{path}' contains no samples.")

    peak = np.max(np.abs(y))
    if peak > 1e-10:
        target_peak = 10.0 ** (-1.0 / 20.0)  # -1 dBFS
        y = y * (target_peak / peak)

    return y, sr


def compute_frame_features(y: np.ndarray, sr: int) -> FrameFeatures:
    """Compute all frame-level features for the entire waveform *y*.

    Returns a FrameFeatures dataclass with consistently-sized arrays (trimmed
    to the minimum frame count across all feature matrices).
    """
    duration = float(len(y)) / sr

    chroma = librosa.feature.chroma_stft(
        y=y, sr=sr, hop_length=HOP_LENGTH, n_fft=N_FFT
    )

    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=N_MFCC, hop_length=HOP_LENGTH, n_fft=N_FFT
    )

    rms = librosa.feature.rms(
        y=y, hop_length=HOP_LENGTH, frame_length=N_FFT
    )[0]

    spectral_centroid = librosa.feature.spectral_centroid(
        y=y, sr=sr, hop_length=HOP_LENGTH, n_fft=N_FFT
    )[0]

    spectral_bandwidth = librosa.feature.spectral_bandwidth(
        y=y, sr=sr, hop_length=HOP_LENGTH, n_fft=N_FFT
    )[0]

    spectral_flatness = librosa.feature.spectral_flatness(
        y=y, hop_length=HOP_LENGTH, n_fft=N_FFT
    )[0]

    onset_env = librosa.onset.onset_strength(
        y=y, sr=sr, hop_length=HOP_LENGTH
    )

    # Tempo — handle both scalar and array returns across librosa versions
    tempo_raw = librosa.beat.beat_track(y=y, sr=sr, hop_length=HOP_LENGTH)[0]
    if isinstance(tempo_raw, np.ndarray):
        tempo_val = float(tempo_raw.item()) if tempo_raw.size > 0 else 0.0
    else:
        tempo_val = float(tempo_raw)

    # Onset event times
    onset_frames = librosa.onset.onset_detect(
        y=y, sr=sr, hop_length=HOP_LENGTH
    )
    onset_times = librosa.frames_to_time(
        onset_frames, sr=sr, hop_length=HOP_LENGTH
    )

    # Trim all arrays to consistent frame count
    n_frames = min(
        chroma.shape[1], mfcc.shape[1], len(rms),
        len(spectral_centroid), len(spectral_bandwidth),
        len(spectral_flatness), len(onset_env),
    )

    return FrameFeatures(
        chroma=chroma[:, :n_frames],
        mfcc=mfcc[:, :n_frames],
        rms=rms[:n_frames],
        spectral_centroid=spectral_centroid[:n_frames],
        spectral_bandwidth=spectral_bandwidth[:n_frames],
        spectral_flatness=spectral_flatness[:n_frames],
        onset_strength=onset_env[:n_frames],
        tempo=tempo_val,
        onset_times=onset_times,
        duration=duration,
        sr=sr,
        hop_length=HOP_LENGTH,
        n_frames=n_frames,
    )


# =============================================================================
# AGGREGATED (SUMMARY) FEATURES
# =============================================================================

@dataclass
class AggregatedFeatures:
    """Statistical summaries of frame-level features over a time range."""
    # Pitch
    chroma_mean: np.ndarray       # (12,)
    chroma_std: np.ndarray        # (12,)
    # Time / Rhythm
    tempo: float                  # BPM
    onset_rate: float             # onsets per second
    rhythm_fingerprint: np.ndarray # (RHYTHM_FP_LENGTH,)
    # Loudness / Energy
    rms_mean: float
    rms_std: float
    dynamic_range: float
    energy_envelope: np.ndarray   # (ENERGY_ENVELOPE_LENGTH,)
    # Timbre
    spectral_centroid_mean: float
    spectral_centroid_std: float
    spectral_bandwidth_mean: float
    spectral_bandwidth_std: float
    spectral_flatness_mean: float
    spectral_flatness_std: float
    mfcc_mean: np.ndarray         # (N_MFCC,)
    mfcc_std: np.ndarray          # (N_MFCC,)


def _estimate_segment_tempo(
    onset_strength: np.ndarray, sr: int, hop_length: int
) -> float:
    """Estimate tempo from onset-strength autocorrelation within a segment.

    Returns 0.0 if the segment is too short or no plausible tempo peak is found.
    """
    if len(onset_strength) < 8:
        return 0.0

    ac = librosa.autocorrelate(
        onset_strength, max_size=len(onset_strength) // 2
    )
    if len(ac) < 3:
        return 0.0

    # Skip lag-0 (trivial self-correlation)
    ac = ac[1:]
    if len(ac) < 2:
        return 0.0

    frame_dur = hop_length / sr
    best_bpm = 0.0
    best_val = 0.0

    for i in range(1, len(ac) - 1):
        if ac[i] > ac[i - 1] and ac[i] > ac[i + 1] and ac[i] > 0:
            lag_sec = (i + 1) * frame_dur
            if lag_sec < 0.2:  # skip periods shorter than 0.2 s (>300 BPM)
                continue
            bpm = 60.0 / lag_sec
            if 40.0 <= bpm <= 240.0 and ac[i] > best_val:
                best_bpm = bpm
                best_val = ac[i]

    return best_bpm


def _compute_rhythm_fingerprint(
    onset_strength: np.ndarray, sr: int, hop_length: int
) -> np.ndarray:
    """Fixed-length rhythm fingerprint via normalized onset-strength autocorrelation.

    The autocorrelation captures periodic rhythmic structure; it is normalized
    by the lag-0 value and resampled to RHYTHM_FP_LENGTH.
    """
    if len(onset_strength) < 4:
        return np.zeros(RHYTHM_FP_LENGTH, dtype=np.float64)

    max_size = min(len(onset_strength), (sr * 2) // hop_length)
    if max_size < 2:
        return np.zeros(RHYTHM_FP_LENGTH, dtype=np.float64)

    ac = librosa.autocorrelate(onset_strength, max_size=max_size)
    if ac[0] > 1e-10:
        ac = ac / ac[0]
    else:
        return np.zeros(RHYTHM_FP_LENGTH, dtype=np.float64)

    return resample_vector(ac, RHYTHM_FP_LENGTH)


def aggregate_features(
    ff: FrameFeatures,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
) -> AggregatedFeatures:
    """Aggregate frame-level features over [start_frame, end_frame) into summary stats."""
    if end_frame is None:
        end_frame = ff.n_frames
    start_frame = max(0, start_frame)
    end_frame = min(ff.n_frames, end_frame)

    if end_frame <= start_frame:
        return AggregatedFeatures(
            chroma_mean=np.zeros(N_CHROMA),
            chroma_std=np.zeros(N_CHROMA),
            tempo=0.0, onset_rate=0.0,
            rhythm_fingerprint=np.zeros(RHYTHM_FP_LENGTH),
            rms_mean=0.0, rms_std=0.0, dynamic_range=0.0,
            energy_envelope=np.zeros(ENERGY_ENVELOPE_LENGTH),
            spectral_centroid_mean=0.0, spectral_centroid_std=0.0,
            spectral_bandwidth_mean=0.0, spectral_bandwidth_std=0.0,
            spectral_flatness_mean=0.0, spectral_flatness_std=0.0,
            mfcc_mean=np.zeros(N_MFCC),
            mfcc_std=np.zeros(N_MFCC),
        )

    # Slices
    chroma_s = ff.chroma[:, start_frame:end_frame]
    mfcc_s = ff.mfcc[:, start_frame:end_frame]
    rms_s = ff.rms[start_frame:end_frame]
    sc_s = ff.spectral_centroid[start_frame:end_frame]
    sb_s = ff.spectral_bandwidth[start_frame:end_frame]
    sf_s = ff.spectral_flatness[start_frame:end_frame]
    onset_s = ff.onset_strength[start_frame:end_frame]

    # Time bounds
    if start_time is None:
        start_time = librosa.frames_to_time(
            start_frame, sr=ff.sr, hop_length=ff.hop_length
        )
    if end_time is None:
        end_time = librosa.frames_to_time(
            end_frame, sr=ff.sr, hop_length=ff.hop_length
        )
    seg_dur = max(end_time - start_time, 1e-10)

    # Pitch
    chroma_mean = np.mean(chroma_s, axis=1)
    chroma_std = np.std(chroma_s, axis=1)

    # MFCC
    mfcc_mean = np.mean(mfcc_s, axis=1)
    mfcc_std = np.std(mfcc_s, axis=1)

    # RMS / Energy
    rms_mean = float(np.mean(rms_s))
    rms_std_val = float(np.std(rms_s))
    dynamic_range = float(np.max(rms_s) - np.min(rms_s)) if len(rms_s) > 0 else 0.0
    energy_envelope = resample_vector(rms_s, ENERGY_ENVELOPE_LENGTH)

    # Spectral
    sc_mean = float(np.mean(sc_s))
    sc_std = float(np.std(sc_s))
    sb_mean = float(np.mean(sb_s))
    sb_std = float(np.std(sb_s))
    sf_mean = float(np.mean(sf_s))
    sf_std = float(np.std(sf_s))

    # Tempo
    if start_frame == 0 and end_frame == ff.n_frames:
        seg_tempo = ff.tempo
    else:
        seg_tempo = _estimate_segment_tempo(onset_s, ff.sr, ff.hop_length)

    # Onset rate
    onset_mask = (ff.onset_times >= start_time) & (ff.onset_times < end_time)
    onset_rate = float(np.sum(onset_mask)) / seg_dur

    # Rhythm fingerprint
    rhythm_fp = _compute_rhythm_fingerprint(onset_s, ff.sr, ff.hop_length)

    return AggregatedFeatures(
        chroma_mean=chroma_mean,
        chroma_std=chroma_std,
        tempo=seg_tempo,
        onset_rate=onset_rate,
        rhythm_fingerprint=rhythm_fp,
        rms_mean=rms_mean,
        rms_std=rms_std_val,
        dynamic_range=dynamic_range,
        energy_envelope=energy_envelope,
        spectral_centroid_mean=sc_mean,
        spectral_centroid_std=sc_std,
        spectral_bandwidth_mean=sb_mean,
        spectral_bandwidth_std=sb_std,
        spectral_flatness_mean=sf_mean,
        spectral_flatness_std=sf_std,
        mfcc_mean=mfcc_mean,
        mfcc_std=mfcc_std,
    )


# =============================================================================
# SIMILARITY (SINGLE-PAIR, for full-song comparison)
# =============================================================================

def compute_pitch_similarity(f1: AggregatedFeatures, f2: AggregatedFeatures) -> float:
    return (W_CHROMA_MEAN * cosine_sim(f1.chroma_mean, f2.chroma_mean)
            + W_CHROMA_STD * cosine_sim(f1.chroma_std, f2.chroma_std))


def compute_time_similarity(f1: AggregatedFeatures, f2: AggregatedFeatures) -> float:
    return (W_TEMPO * tempo_sim(f1.tempo, f2.tempo)
            + W_ONSET_RATE * scalar_sim(f1.onset_rate, f2.onset_rate)
            + W_RHYTHM_FP * cosine_sim(f1.rhythm_fingerprint, f2.rhythm_fingerprint))


def compute_loudness_similarity(f1: AggregatedFeatures, f2: AggregatedFeatures) -> float:
    return (W_RMS_MEAN * scalar_sim(f1.rms_mean, f2.rms_mean)
            + W_RMS_STD * scalar_sim(f1.rms_std, f2.rms_std)
            + W_DYNAMIC_RANGE * scalar_sim(f1.dynamic_range, f2.dynamic_range)
            + W_ENERGY_ENV * cosine_sim(f1.energy_envelope, f2.energy_envelope))


def compute_timbre_similarity(f1: AggregatedFeatures, f2: AggregatedFeatures) -> float:
    return (W_SC_MEAN * scalar_sim(f1.spectral_centroid_mean, f2.spectral_centroid_mean)
            + W_SB_MEAN * scalar_sim(f1.spectral_bandwidth_mean, f2.spectral_bandwidth_mean)
            + W_SF_MEAN * scalar_sim(f1.spectral_flatness_mean, f2.spectral_flatness_mean)
            + W_MFCC_MEAN * cosine_sim(f1.mfcc_mean, f2.mfcc_mean)
            + W_MFCC_STD * cosine_sim(f1.mfcc_std, f2.mfcc_std))


def compute_all_similarities(
    f1: AggregatedFeatures, f2: AggregatedFeatures
) -> Dict[str, float]:
    pitch = compute_pitch_similarity(f1, f2)
    time = compute_time_similarity(f1, f2)
    loudness = compute_loudness_similarity(f1, f2)
    timbre = compute_timbre_similarity(f1, f2)
    overall = (WEIGHT_PITCH * pitch + WEIGHT_TIME * time
               + WEIGHT_LOUDNESS * loudness + WEIGHT_TIMBRE * timbre)
    return {
        "overall": round(overall, 6),
        "pitch": round(pitch, 6),
        "time": round(time, 6),
        "loudness": round(loudness, 6),
        "timbre": round(timbre, 6),
    }


# =============================================================================
# SEGMENT MATCHING (VECTORIZED) — MNN SELECTION + AUTOMATIC CUTOFF
# =============================================================================

@dataclass
class SegmentDesc:
    """Descriptor for a non-silent segment."""
    start_time: float
    end_time: float
    start_frame: int
    end_frame: int
    index: int  # position in the segment list for this window size


@dataclass
class RawMatch:
    """A candidate match between a segment in song A and a segment in song B."""
    a_start: float
    a_end: float
    b_start: float
    b_end: float
    similarity: Dict[str, float]
    window_size: float
    offset: float  # b_midpoint - a_midpoint


def _compute_silence_threshold(ff_a: FrameFeatures, ff_b: FrameFeatures) -> float:
    """Derive a silence RMS threshold from the two songs' RMS distributions.

    Uses the stricter of:
      - SILENCE_THRESHOLD_DB below the peak RMS (absolute floor)
      - SILENCE_PERCENTILE of all positive RMS values (adaptive floor)
    """
    all_rms = np.concatenate([ff_a.rms, ff_b.rms])
    peak_rms = float(np.max(all_rms))
    if peak_rms < 1e-12:
        return 0.0

    db_thresh = peak_rms * (10.0 ** (SILENCE_THRESHOLD_DB / 20.0))

    positive_rms = all_rms[all_rms > 1e-12]
    if len(positive_rms) > 0:
        pct_thresh = float(np.percentile(positive_rms, SILENCE_PERCENTILE))
    else:
        pct_thresh = 0.0

    return max(db_thresh, pct_thresh)


def _enumerate_segments(
    ff: FrameFeatures, window_sec: float, silence_threshold: float
) -> Tuple[List[SegmentDesc], int]:
    """Enumerate non-silent segments for a given window size.

    Returns:
        (list of SegmentDesc for non-silent segments, count of silent segments excluded)
    """
    window_frames = int(window_sec * ff.sr / ff.hop_length)
    hop_frames = max(1, int(window_frames * SEGMENT_HOP_RATIO))

    if ff.n_frames < window_frames:
        return [], 0

    segments: List[SegmentDesc] = []
    n_silent = 0
    idx = 0

    for start in range(0, ff.n_frames - window_frames + 1, hop_frames):
        end = start + window_frames
        mean_rms = float(np.mean(ff.rms[start:end]))
        if mean_rms < silence_threshold:
            n_silent += 1
            continue
        t_start = librosa.frames_to_time(start, sr=ff.sr, hop_length=ff.hop_length)
        t_end = librosa.frames_to_time(end, sr=ff.sr, hop_length=ff.hop_length)
        segments.append(SegmentDesc(
            start_time=float(t_start),
            end_time=float(t_end),
            start_frame=start,
            end_frame=end,
            index=idx,
        ))
        idx += 1

    return segments, n_silent


def _extract_segment_feature_arrays(
    ff: FrameFeatures, segments: List[SegmentDesc]
) -> Dict[str, np.ndarray]:
    """Extract feature arrays for a list of segments (vectorized storage).

    Returns a dict of arrays, each with shape (n_segments, feature_dim).
    Scalar features are stored as (n_segments,) arrays.
    """
    n = len(segments)
    if n == 0:
        return {
            "chroma_mean": np.empty((0, N_CHROMA)),
            "chroma_std": np.empty((0, N_CHROMA)),
            "mfcc_mean": np.empty((0, N_MFCC)),
            "mfcc_std": np.empty((0, N_MFCC)),
            "rhythm_fp": np.empty((0, RHYTHM_FP_LENGTH)),
            "energy_env": np.empty((0, ENERGY_ENVELOPE_LENGTH)),
            "tempo": np.empty(0),
            "onset_rate": np.empty(0),
            "rms_mean": np.empty(0),
            "rms_std": np.empty(0),
            "dynamic_range": np.empty(0),
            "sc_mean": np.empty(0),
            "sb_mean": np.empty(0),
            "sf_mean": np.empty(0),
        }

    chroma_mean_arr = np.empty((n, N_CHROMA), dtype=np.float64)
    chroma_std_arr = np.empty((n, N_CHROMA), dtype=np.float64)
    mfcc_mean_arr = np.empty((n, N_MFCC), dtype=np.float64)
    mfcc_std_arr = np.empty((n, N_MFCC), dtype=np.float64)
    rhythm_fp_arr = np.empty((n, RHYTHM_FP_LENGTH), dtype=np.float64)
    energy_env_arr = np.empty((n, ENERGY_ENVELOPE_LENGTH), dtype=np.float64)
    tempo_arr = np.empty(n, dtype=np.float64)
    onset_rate_arr = np.empty(n, dtype=np.float64)
    rms_mean_arr = np.empty(n, dtype=np.float64)
    rms_std_arr = np.empty(n, dtype=np.float64)
    dr_arr = np.empty(n, dtype=np.float64)
    sc_arr = np.empty(n, dtype=np.float64)
    sb_arr = np.empty(n, dtype=np.float64)
    sf_arr = np.empty(n, dtype=np.float64)

    for idx, seg in enumerate(segments):
        s, e = seg.start_frame, seg.end_frame
        # Chroma
        chroma_mean_arr[idx] = np.mean(ff.chroma[:, s:e], axis=1)
        chroma_std_arr[idx] = np.std(ff.chroma[:, s:e], axis=1)
        # MFCC
        mfcc_mean_arr[idx] = np.mean(ff.mfcc[:, s:e], axis=1)
        mfcc_std_arr[idx] = np.std(ff.mfcc[:, s:e], axis=1)
        # RMS
        rms_s = ff.rms[s:e]
        rms_mean_arr[idx] = np.mean(rms_s)
        rms_std_arr[idx] = np.std(rms_s)
        dr_arr[idx] = np.max(rms_s) - np.min(rms_s) if len(rms_s) > 0 else 0.0
        energy_env_arr[idx] = resample_vector(rms_s, ENERGY_ENVELOPE_LENGTH)
        # Spectral scalars
        sc_arr[idx] = np.mean(ff.spectral_centroid[s:e])
        sb_arr[idx] = np.mean(ff.spectral_bandwidth[s:e])
        sf_arr[idx] = np.mean(ff.spectral_flatness[s:e])
        # Rhythm
        onset_s = ff.onset_strength[s:e]
        rhythm_fp_arr[idx] = _compute_rhythm_fingerprint(onset_s, ff.sr, ff.hop_length)
        tempo_arr[idx] = _estimate_segment_tempo(onset_s, ff.sr, ff.hop_length)
        # Onset rate
        onset_mask = (
            (ff.onset_times >= seg.start_time) & (ff.onset_times < seg.end_time)
        )
        seg_dur = max(seg.end_time - seg.start_time, 1e-10)
        onset_rate_arr[idx] = float(np.sum(onset_mask)) / seg_dur

    return {
        "chroma_mean": chroma_mean_arr,
        "chroma_std": chroma_std_arr,
        "mfcc_mean": mfcc_mean_arr,
        "mfcc_std": mfcc_std_arr,
        "rhythm_fp": rhythm_fp_arr,
        "energy_env": energy_env_arr,
        "tempo": tempo_arr,
        "onset_rate": onset_rate_arr,
        "rms_mean": rms_mean_arr,
        "rms_std": rms_std_arr,
        "dynamic_range": dr_arr,
        "sc_mean": sc_arr,
        "sb_mean": sb_arr,
        "sf_mean": sf_arr,
    }


def _compute_similarity_matrices(
    fa: Dict[str, np.ndarray], fb: Dict[str, np.ndarray]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute pairwise category similarity matrices between segment sets.

    Returns:
        (overall, pitch, time, loudness, timbre) — each shape (n_a, n_b).
    """
    # Pitch
    pitch_mat = (
        W_CHROMA_MEAN * cosine_sim_matrix(fa["chroma_mean"], fb["chroma_mean"])
        + W_CHROMA_STD * cosine_sim_matrix(fa["chroma_std"], fb["chroma_std"])
    )

    # Time / Rhythm
    time_mat = (
        W_TEMPO * tempo_sim_matrix(fa["tempo"], fb["tempo"])
        + W_ONSET_RATE * scalar_sim_matrix(fa["onset_rate"], fb["onset_rate"])
        + W_RHYTHM_FP * cosine_sim_matrix(fa["rhythm_fp"], fb["rhythm_fp"])
    )

    # Loudness
    loudness_mat = (
        W_RMS_MEAN * scalar_sim_matrix(fa["rms_mean"], fb["rms_mean"])
        + W_RMS_STD * scalar_sim_matrix(fa["rms_std"], fb["rms_std"])
        + W_DYNAMIC_RANGE * scalar_sim_matrix(fa["dynamic_range"], fb["dynamic_range"])
        + W_ENERGY_ENV * cosine_sim_matrix(fa["energy_env"], fb["energy_env"])
    )

    # Timbre
    timbre_mat = (
        W_SC_MEAN * scalar_sim_matrix(fa["sc_mean"], fb["sc_mean"])
        + W_SB_MEAN * scalar_sim_matrix(fa["sb_mean"], fb["sb_mean"])
        + W_SF_MEAN * scalar_sim_matrix(fa["sf_mean"], fb["sf_mean"])
        + W_MFCC_MEAN * cosine_sim_matrix(fa["mfcc_mean"], fb["mfcc_mean"])
        + W_MFCC_STD * cosine_sim_matrix(fa["mfcc_std"], fb["mfcc_std"])
    )

    overall_mat = (
        WEIGHT_PITCH * pitch_mat
        + WEIGHT_TIME * time_mat
        + WEIGHT_LOUDNESS * loudness_mat
        + WEIGHT_TIMBRE * timbre_mat
    )

    return overall_mat, pitch_mat, time_mat, loudness_mat, timbre_mat


def _apply_mnn_selection(
    overall_mat: np.ndarray,
    pitch_mat: np.ndarray,
    time_mat: np.ndarray,
    loudness_mat: np.ndarray,
    timbre_mat: np.ndarray,
    segs_a: List[SegmentDesc],
    segs_b: List[SegmentDesc],
    window_sec: float,
) -> Tuple[List[RawMatch], Dict[str, Any]]:
    """Apply Mutual Nearest Neighbor (MNN) selection and automatic cutoff.

    MNN Selection:
      - For each segment i in A, find its best match j in B.
      - For each segment j in B, find its best match i in A.
      - Keep only pairs where the choice is mutual.

    Automatic Cutoff:
      - Compute distribution of MNN similarity scores.
      - Cutoff = max(median + 1.0 * std, 90th percentile)
      - Retain only matches above cutoff.

    Returns:
        (list of RawMatch, debug dict)
    """
    n_a, n_b = overall_mat.shape
    debug: Dict[str, Any] = {
        "n_segments_a": n_a,
        "n_segments_b": n_b,
        "total_comparisons": n_a * n_b,
    }

    if n_a == 0 or n_b == 0:
        debug["mnn_candidates"] = 0
        debug["cutoff_rule"] = "N/A (no segments)"
        debug["cutoff_value"] = None
        debug["retained_after_cutoff"] = 0
        return [], debug

    # Step 1: For each row i in A, find best column j in B
    best_b_for_a = np.argmax(overall_mat, axis=1)  # shape (n_a,)

    # Step 2: For each column j in B, find best row i in A
    best_a_for_b = np.argmax(overall_mat, axis=0)  # shape (n_b,)

    # Step 3: Find mutual nearest neighbors
    # (i, j) is MNN if best_b_for_a[i] == j AND best_a_for_b[j] == i
    mnn_pairs: List[Tuple[int, int]] = []
    for i in range(n_a):
        j = best_b_for_a[i]
        if best_a_for_b[j] == i:
            mnn_pairs.append((i, j))

    debug["mnn_candidates"] = len(mnn_pairs)

    if len(mnn_pairs) == 0:
        debug["cutoff_rule"] = "N/A (no MNN pairs)"
        debug["cutoff_value"] = None
        debug["retained_after_cutoff"] = 0
        return [], debug

    # Step 4: Compute automatic cutoff from MNN similarity distribution
    mnn_scores = np.array([overall_mat[i, j] for i, j in mnn_pairs])

    median_score = float(np.median(mnn_scores))
    std_score = float(np.std(mnn_scores))
    p90_score = float(np.percentile(mnn_scores, 90))

    # Cutoff rule: max(median + 1.0*std, 90th percentile)
    # This is deterministic and adapts to the distribution.
    cutoff_option1 = median_score + 1.0 * std_score
    cutoff_option2 = p90_score
    cutoff = max(cutoff_option1, cutoff_option2)

    if cutoff_option1 >= cutoff_option2:
        cutoff_rule_used = "median + 1.0*std"
    else:
        cutoff_rule_used = "90th percentile"

    debug["mnn_score_median"] = round(median_score, 6)
    debug["mnn_score_std"] = round(std_score, 6)
    debug["mnn_score_p90"] = round(p90_score, 6)
    debug["cutoff_option_median_std"] = round(cutoff_option1, 6)
    debug["cutoff_option_p90"] = round(cutoff_option2, 6)
    debug["cutoff_rule"] = cutoff_rule_used
    debug["cutoff_value"] = round(cutoff, 6)

    # Step 5: Retain only MNN pairs above cutoff
    retained_matches: List[RawMatch] = []
    for i, j in mnn_pairs:
        score = overall_mat[i, j]
        if score >= cutoff:
            seg_a = segs_a[i]
            seg_b = segs_b[j]
            a_mid = (seg_a.start_time + seg_a.end_time) / 2.0
            b_mid = (seg_b.start_time + seg_b.end_time) / 2.0
            offset = b_mid - a_mid

            retained_matches.append(RawMatch(
                a_start=seg_a.start_time,
                a_end=seg_a.end_time,
                b_start=seg_b.start_time,
                b_end=seg_b.end_time,
                similarity={
                    "overall": round(float(overall_mat[i, j]), 6),
                    "pitch": round(float(pitch_mat[i, j]), 6),
                    "time": round(float(time_mat[i, j]), 6),
                    "loudness": round(float(loudness_mat[i, j]), 6),
                    "timbre": round(float(timbre_mat[i, j]), 6),
                },
                window_size=window_sec,
                offset=offset,
            ))

    debug["retained_after_cutoff"] = len(retained_matches)

    return retained_matches, debug


def find_all_segment_matches(
    ff_a: FrameFeatures,
    ff_b: FrameFeatures,
    silence_threshold: float,
) -> Tuple[List[RawMatch], Dict[str, Any]]:
    """Find all matching segment pairs across multiple window sizes.

    Uses Mutual Nearest Neighbor (MNN) selection with automatic statistical cutoff.
    Silent segments are excluded.

    Returns:
        (list of RawMatch, debug dict with analysis statistics)
    """
    all_matches: List[RawMatch] = []
    debug: Dict[str, Any] = {
        "per_window": [],
        "total_segments_a": 0,
        "total_segments_b": 0,
        "silent_excluded_a": 0,
        "silent_excluded_b": 0,
        "total_comparisons": 0,
        "total_mnn_candidates": 0,
        "total_retained_after_cutoff": 0,
    }

    for window_sec in SEGMENT_WINDOW_SIZES_SEC:
        # Enumerate non-silent segments
        segs_a, silent_a = _enumerate_segments(ff_a, window_sec, silence_threshold)
        segs_b, silent_b = _enumerate_segments(ff_b, window_sec, silence_threshold)

        debug["total_segments_a"] += len(segs_a)
        debug["total_segments_b"] += len(segs_b)
        debug["silent_excluded_a"] += silent_a
        debug["silent_excluded_b"] += silent_b

        if len(segs_a) == 0 or len(segs_b) == 0:
            debug["per_window"].append({
                "window_sec": window_sec,
                "segments_a": len(segs_a),
                "segments_b": len(segs_b),
                "comparisons": 0,
                "mnn_candidates": 0,
                "retained_after_cutoff": 0,
                "note": "skipped (no non-silent segments in one or both songs)",
            })
            continue

        # Extract feature arrays
        fa = _extract_segment_feature_arrays(ff_a, segs_a)
        fb = _extract_segment_feature_arrays(ff_b, segs_b)

        # Compute similarity matrices
        overall_mat, pitch_mat, time_mat, loudness_mat, timbre_mat = (
            _compute_similarity_matrices(fa, fb)
        )

        # Apply MNN selection with automatic cutoff
        matches_this_window, mnn_debug = _apply_mnn_selection(
            overall_mat, pitch_mat, time_mat, loudness_mat, timbre_mat,
            segs_a, segs_b, window_sec
        )

        all_matches.extend(matches_this_window)

        debug["total_comparisons"] += mnn_debug["total_comparisons"]
        debug["total_mnn_candidates"] += mnn_debug["mnn_candidates"]
        debug["total_retained_after_cutoff"] += mnn_debug["retained_after_cutoff"]

        debug["per_window"].append({
            "window_sec": window_sec,
            "segments_a": len(segs_a),
            "segments_b": len(segs_b),
            "comparisons": mnn_debug["total_comparisons"],
            "mnn_candidates": mnn_debug["mnn_candidates"],
            "cutoff_rule": mnn_debug["cutoff_rule"],
            "cutoff_value": mnn_debug["cutoff_value"],
            "retained_after_cutoff": mnn_debug["retained_after_cutoff"],
            "mnn_score_median": mnn_debug.get("mnn_score_median"),
            "mnn_score_std": mnn_debug.get("mnn_score_std"),
            "mnn_score_p90": mnn_debug.get("mnn_score_p90"),
        })

    return all_matches, debug


# =============================================================================
# MATCH MERGING — OFFSET-LANE-FIRST CLUSTERING
# =============================================================================

def _compute_lane_width() -> float:
    """Compute the offset lane width from segment parameters.

    lane_width = min_window_size * SEGMENT_HOP_RATIO * MERGE_LANE_WIDTH_FACTOR

    This ensures that segments from the same diagonal relationship
    (same time offset between songs) cluster into the same lane.
    """
    min_window = min(SEGMENT_WINDOW_SIZES_SEC)
    return min_window * SEGMENT_HOP_RATIO * MERGE_LANE_WIDTH_FACTOR


def merge_segment_matches(matches: List[RawMatch]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Merge raw matches using offset-lane-first clustering.

    Algorithm:
      1. Compute offset for each match: offset = b_midpoint - a_midpoint
      2. Quantize offsets into lanes: lane_id = round(offset / lane_width)
      3. Within each lane, sort by song_a_start and merge sequentially
         only if adjacency holds in both songs.
      4. Cross-window-size merging is allowed (larger windows weighted more).
      5. Filter by MIN_MATCH_DURATION_SEC.
      6. Rank by duration (descending), then similarity (descending).

    Returns:
        (list of merged match dicts, debug dict with lane statistics)
    """
    merge_debug: Dict[str, Any] = {
        "lane_width_sec": None,
        "n_lanes": 0,
        "matches_per_lane": {},
        "total_input_matches": len(matches),
        "total_merged_before_filter": 0,
        "total_after_duration_filter": 0,
    }

    if not matches:
        return [], merge_debug

    lane_width = _compute_lane_width()
    merge_debug["lane_width_sec"] = round(lane_width, 4)

    # Step 1: Assign each match to a lane based on its offset
    lanes: Dict[int, List[RawMatch]] = {}
    for m in matches:
        lane_id = round(m.offset / lane_width)
        if lane_id not in lanes:
            lanes[lane_id] = []
        lanes[lane_id].append(m)

    merge_debug["n_lanes"] = len(lanes)
    merge_debug["matches_per_lane"] = {str(k): len(v) for k, v in sorted(lanes.items())}

    # Step 2: Within each lane, merge sequentially
    all_merged: List[Dict[str, Any]] = []

    for lane_id, lane_matches in lanes.items():
        # Sort by song_a_start for sequential merging
        lane_matches.sort(key=lambda m: m.a_start)

        # Greedy sequential merge within this lane
        clusters: List[List[RawMatch]] = []

        for m in lane_matches:
            merged_into_existing = False

            # Try to merge into the last cluster (greedy)
            if clusters:
                last_cluster = clusters[-1]
                # Check adjacency with the last match in the cluster
                last_m = last_cluster[-1]

                # Adjacency in song A
                a_adjacent = m.a_start <= last_m.a_end + MERGE_GAP_TOLERANCE_SEC

                # Adjacency in song B (need to check both directions for robustness)
                # The cluster's B range spans from min b_start to max b_end
                cluster_b_start = min(x.b_start for x in last_cluster)
                cluster_b_end = max(x.b_end for x in last_cluster)
                b_adjacent = (
                    m.b_start <= cluster_b_end + MERGE_GAP_TOLERANCE_SEC
                    and m.b_end >= cluster_b_start - MERGE_GAP_TOLERANCE_SEC
                )

                if a_adjacent and b_adjacent:
                    last_cluster.append(m)
                    merged_into_existing = True

            if not merged_into_existing:
                clusters.append([m])

        # Convert clusters to merged match dicts
        for cluster in clusters:
            a_start = min(m.a_start for m in cluster)
            a_end = max(m.a_end for m in cluster)
            b_start = min(m.b_start for m in cluster)
            b_end = max(m.b_end for m in cluster)

            # Weighted-average similarity (weight by window_size)
            total_weight = sum(m.window_size for m in cluster)
            avg_sim: Dict[str, float] = {}
            for key in ("overall", "pitch", "time", "loudness", "timbre"):
                val = sum(
                    m.similarity[key] * m.window_size for m in cluster
                ) / max(total_weight, 1e-10)
                avg_sim[key] = round(val, 6)

            # Average offset for this merged match
            avg_offset = sum(m.offset * m.window_size for m in cluster) / max(total_weight, 1e-10)

            duration_a = a_end - a_start
            duration_b = b_end - b_start
            duration = (duration_a + duration_b) / 2.0

            all_merged.append({
                "song_a_start_sec": round(a_start, 3),
                "song_a_end_sec": round(a_end, 3),
                "song_b_start_sec": round(b_start, 3),
                "song_b_end_sec": round(b_end, 3),
                "duration_a_sec": round(duration_a, 3),
                "duration_b_sec": round(duration_b, 3),
                "duration_sec": round(duration, 3),
                "similarity": avg_sim,
                "offset_sec": round(avg_offset, 3),
                "lane_id": lane_id,
                "constituent_raw_matches": len(cluster),
                "window_sizes_used": sorted(set(m.window_size for m in cluster)),
            })

    merge_debug["total_merged_before_filter"] = len(all_merged)

    # Step 3: Filter by minimum duration
    filtered = [m for m in all_merged if m["duration_sec"] >= MIN_MATCH_DURATION_SEC]
    merge_debug["total_after_duration_filter"] = len(filtered)

    # Step 4: Rank by duration (descending), then similarity (descending)
    filtered.sort(key=lambda m: (-m["duration_sec"], -m["similarity"]["overall"]))
    for i, m in enumerate(filtered):
        m["rank"] = i + 1

    return filtered, merge_debug


# =============================================================================
# JSON SERIALIZATION HELPERS
# =============================================================================

def _features_to_dict(f: AggregatedFeatures) -> Dict[str, Any]:
    """Convert AggregatedFeatures to a JSON-serializable dict."""
    return {
        "pitch": {
            "chroma_mean": [round(float(v), 6) for v in f.chroma_mean],
            "chroma_std": [round(float(v), 6) for v in f.chroma_std],
        },
        "time": {
            "tempo_bpm": round(f.tempo, 2),
            "onset_rate_per_sec": round(f.onset_rate, 4),
            "rhythm_fingerprint": [round(float(v), 6) for v in f.rhythm_fingerprint],
        },
        "loudness": {
            "rms_mean": round(f.rms_mean, 8),
            "rms_std": round(f.rms_std, 8),
            "dynamic_range": round(f.dynamic_range, 8),
            "energy_envelope": [round(float(v), 6) for v in f.energy_envelope],
        },
        "timbre": {
            "spectral_centroid_mean": round(f.spectral_centroid_mean, 4),
            "spectral_centroid_std": round(f.spectral_centroid_std, 4),
            "spectral_bandwidth_mean": round(f.spectral_bandwidth_mean, 4),
            "spectral_bandwidth_std": round(f.spectral_bandwidth_std, 4),
            "spectral_flatness_mean": round(f.spectral_flatness_mean, 8),
            "spectral_flatness_std": round(f.spectral_flatness_std, 8),
            "mfcc_mean": [round(float(v), 6) for v in f.mfcc_mean],
            "mfcc_std": [round(float(v), 6) for v in f.mfcc_std],
        },
    }


# =============================================================================
# MAIN COMPARISON PIPELINE
# =============================================================================

def compare_songs(path_a: str, path_b: str) -> Dict[str, Any]:
    """Run the full comparison pipeline on two audio files.

    Returns a JSON-serializable dict with metadata, full-song similarity,
    per-category scores, discovered segment matches, and debug trace.
    """
    notes: List[str] = []

    # --- Load & Preprocess ---------------------------------------------------
    notes.append(f"Loading song A: {path_a}")
    y_a, sr_a = load_and_preprocess(path_a)
    dur_a = float(len(y_a)) / sr_a
    notes.append(f"Song A loaded: {dur_a:.2f} s, {sr_a} Hz, {len(y_a)} samples")

    notes.append(f"Loading song B: {path_b}")
    y_b, sr_b = load_and_preprocess(path_b)
    dur_b = float(len(y_b)) / sr_b
    notes.append(f"Song B loaded: {dur_b:.2f} s, {sr_b} Hz, {len(y_b)} samples")

    # --- Frame-level features ------------------------------------------------
    notes.append("Computing frame-level features for song A...")
    ff_a = compute_frame_features(y_a, sr_a)
    notes.append(
        f"Song A frames: {ff_a.n_frames}, tempo: {ff_a.tempo:.1f} BPM, "
        f"onsets: {len(ff_a.onset_times)}"
    )

    notes.append("Computing frame-level features for song B...")
    ff_b = compute_frame_features(y_b, sr_b)
    notes.append(
        f"Song B frames: {ff_b.n_frames}, tempo: {ff_b.tempo:.1f} BPM, "
        f"onsets: {len(ff_b.onset_times)}"
    )

    # --- Full-song aggregated features & similarity --------------------------
    notes.append("Aggregating full-song features and computing similarity...")
    full_a = aggregate_features(ff_a)
    full_b = aggregate_features(ff_b)
    full_sim = compute_all_similarities(full_a, full_b)
    notes.append(f"Full-song overall similarity: {full_sim['overall']:.4f}")

    # --- Silence threshold ---------------------------------------------------
    silence_thresh = _compute_silence_threshold(ff_a, ff_b)
    silence_thresh_db = float(20.0 * np.log10(silence_thresh + 1e-12))
    notes.append(
        f"Auto-derived silence threshold: {silence_thresh:.6f} linear "
        f"({silence_thresh_db:.1f} dB)"
    )

    # --- Segment matching (MNN + automatic cutoff) ---------------------------
    notes.append("Starting segment matching with MNN selection across window sizes "
                 f"{SEGMENT_WINDOW_SIZES_SEC} ...")
    raw_matches, seg_debug = find_all_segment_matches(ff_a, ff_b, silence_thresh)
    notes.append(
        f"MNN candidates total: {seg_debug['total_mnn_candidates']}, "
        f"retained after cutoff: {seg_debug['total_retained_after_cutoff']}"
    )

    # --- Merge (offset-lane-first) -------------------------------------------
    notes.append("Merging matches using offset-lane clustering...")
    merged, merge_debug = merge_segment_matches(raw_matches)
    notes.append(f"Matches after merging and duration filter: {len(merged)}")

    # --- Assemble result -----------------------------------------------------
    result: Dict[str, Any] = {
        "metadata": {
            "song_a": {
                "path": path_a,
                "duration_sec": round(dur_a, 3),
                "sample_rate": sr_a,
                "n_frames": ff_a.n_frames,
                "detected_tempo_bpm": round(ff_a.tempo, 2),
                "n_onsets": int(len(ff_a.onset_times)),
            },
            "song_b": {
                "path": path_b,
                "duration_sec": round(dur_b, 3),
                "sample_rate": sr_b,
                "n_frames": ff_b.n_frames,
                "detected_tempo_bpm": round(ff_b.tempo, 2),
                "n_onsets": int(len(ff_b.onset_times)),
            },
            "analysis_parameters": {
                "target_sample_rate": TARGET_SR,
                "hop_length": HOP_LENGTH,
                "n_fft": N_FFT,
                "n_mfcc": N_MFCC,
                "segment_window_sizes_sec": SEGMENT_WINDOW_SIZES_SEC,
                "segment_hop_ratio": SEGMENT_HOP_RATIO,
                "silence_threshold_db_config": SILENCE_THRESHOLD_DB,
                "merge_lane_width_factor": MERGE_LANE_WIDTH_FACTOR,
                "merge_gap_tolerance_sec": MERGE_GAP_TOLERANCE_SEC,
                "min_match_duration_sec": MIN_MATCH_DURATION_SEC,
                "category_weights": {
                    "pitch": WEIGHT_PITCH,
                    "time": WEIGHT_TIME,
                    "loudness": WEIGHT_LOUDNESS,
                    "timbre": WEIGHT_TIMBRE,
                },
            },
        },
        "full_song_similarity": full_sim,
        "full_song_features": {
            "song_a": _features_to_dict(full_a),
            "song_b": _features_to_dict(full_b),
        },
        "segment_matches": merged,
        "debug": {
            "silence_threshold_linear": round(silence_thresh, 8),
            "silence_threshold_db_actual": round(silence_thresh_db, 2),
            "segment_matching": {
                "total_segments_a": seg_debug["total_segments_a"],
                "total_segments_b": seg_debug["total_segments_b"],
                "silent_segments_excluded_a": seg_debug["silent_excluded_a"],
                "silent_segments_excluded_b": seg_debug["silent_excluded_b"],
                "total_pairwise_comparisons": seg_debug["total_comparisons"],
                "total_mnn_candidates": seg_debug["total_mnn_candidates"],
                "total_retained_after_cutoff": seg_debug["total_retained_after_cutoff"],
                "per_window_details": seg_debug["per_window"],
            },
            "merging": merge_debug,
            "matches_final": len(merged),
            "processing_notes": notes,
        },
    }

    return result


# =============================================================================
# CLI ENTRY POINT
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare two audio files for similarity based on acoustic "
            "primitives (pitch, time, loudness, timbre)."
        ),
    )
    parser.add_argument(
        "song_a",
        help="Path to first audio file (wav/mp3/flac)",
    )
    parser.add_argument(
        "song_b",
        help="Path to second audio file (wav/mp3/flac)",
    )
    parser.add_argument(
        "-o", "--output",
        default="comparison_result.json",
        help="Output JSON file path (default: comparison_result.json)",
    )
    args = parser.parse_args()

    # Suppress noisy warnings from librosa / numpy
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    print(f"Comparing:\n  A: {args.song_a}\n  B: {args.song_b}", file=sys.stderr)

    result = compare_songs(args.song_a, args.song_b)

    with open(args.output, "w", encoding="utf-8") as fp:
        json.dump(result, fp, indent=2, ensure_ascii=False)

    # ---- Print human-readable summary to stdout -----------------------------
    print(f"\nResults written to: {args.output}\n")
    print("Full-song similarity:")
    for key in ("overall", "pitch", "time", "loudness", "timbre"):
        print(f"  {key:12s}: {result['full_song_similarity'][key]:.4f}")

    n_matches = len(result["segment_matches"])
    print(f"\nDiscovered segment matches: {n_matches}")
    if n_matches == 0:
        print("  (no matching segments found)")
    for m in result["segment_matches"]:
        print(
            f"  #{m['rank']}: "
            f"Song A [{m['song_a_start_sec']:.1f}s – {m['song_a_end_sec']:.1f}s] "
            f"<-> Song B [{m['song_b_start_sec']:.1f}s – {m['song_b_end_sec']:.1f}s]  "
            f"duration: {m['duration_sec']:.1f}s  "
            f"offset: {m['offset_sec']:.1f}s  "
            f"similarity: {m['similarity']['overall']:.4f}"
        )

    dbg = result["debug"]
    seg_dbg = dbg["segment_matching"]
    merge_dbg = dbg["merging"]
    print(f"\nDebug summary:")
    print(f"  Total segments analyzed (A): {seg_dbg['total_segments_a']}")
    print(f"  Total segments analyzed (B): {seg_dbg['total_segments_b']}")
    print(f"  Silent segments excluded (A): {seg_dbg['silent_segments_excluded_a']}")
    print(f"  Silent segments excluded (B): {seg_dbg['silent_segments_excluded_b']}")
    print(f"  Total pairwise comparisons:   {seg_dbg['total_pairwise_comparisons']}")
    print(f"  MNN candidates:               {seg_dbg['total_mnn_candidates']}")
    print(f"  Retained after cutoff:        {seg_dbg['total_retained_after_cutoff']}")
    print(f"  Offset lanes:                 {merge_dbg['n_lanes']}")
    print(f"  Lane width (sec):             {merge_dbg['lane_width_sec']}")
    print(f"  Final matches:                {dbg['matches_final']}")


if __name__ == "__main__":
    main()
