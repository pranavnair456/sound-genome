"""
Similarity computation functions.

INVARIANT: These algorithms must not change without versioning.
They define the core similarity semantics of the system.
"""

from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from ..core.models import (
    SegmentEmbedding,
    DynamicEmbedding,
    ConstellationFingerprint,
    TrackStaticSummaryV2,
)
from ..core.constants import (
    WEIGHT_PITCH,
    WEIGHT_TIME,
    WEIGHT_LOUDNESS,
    WEIGHT_TIMBRE,
    W_CHROMA_MEAN,
    W_CHROMA_STD,
    W_TEMPO,
    W_ONSET_RATE,
    W_RHYTHM_FP,
    W_RMS_MEAN,
    W_RMS_STD,
    W_DYNAMIC_RANGE,
    W_ENERGY_ENV,
    W_SC_MEAN,
    W_SB_MEAN,
    W_SF_MEAN,
    W_MFCC_MEAN,
    W_MFCC_STD,
    # Dynamic similarity weights
    WEIGHT_DYN_ENERGY_ARC,
    WEIGHT_DYN_BRIGHTNESS_ARC,
    WEIGHT_DYN_ONSET_ARC,
    WEIGHT_DYN_PITCH_MOTION,
    WEIGHT_DYN_GROOVE,
    WEIGHT_DYN_COUPLING,
    W_GROOVE_BAND_ONSET,
    W_GROOVE_SYNCOPATION,
    W_GROOVE_SWING,
    DEFAULT_STATIC_WEIGHT_ALPHA,
    # Static v2 weights
    WEIGHT_HARMONY,
    WEIGHT_VOCAL,
    WEIGHT_INSTRUMENT,
    WEIGHT_LITERAL,
    W_CHROMA_KEY_REL,
    W_TONNETZ,
    W_CHROMA_FLUX,
    W_KEY_COMPAT,
    W_VOCAL_PRESENCE,
    W_VOCAL_TIMBRE,
    W_BAND_LOW,
    W_BAND_MID,
    W_BAND_HIGH,
    W_HARMONIC_RATIO,
    MIN_STATIC_SIMILARITY_FLOOR,
    # Fallback weights
    FALLBACK_WEIGHT_HARMONY,
    FALLBACK_WEIGHT_VOCAL,
    FALLBACK_WEIGHT_INSTRUMENT,
    FALLBACK_WEIGHT_LITERAL,
)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cosine similarity between two vectors, clamped to [0, 1].

    Negative values are clamped to 0 (anti-correlation is not similarity).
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


def scalar_sim(a: float, b: float) -> float:
    """
    Similarity between two non-negative scalars, normalized to [0, 1].

    Returns 1.0 when both values are effectively zero.
    """
    max_val = max(abs(a), abs(b))
    if max_val < 1e-12:
        return 1.0
    return float(1.0 - abs(a - b) / max_val)


def tempo_sim(t1: float, t2: float) -> float:
    """
    Tempo similarity with octave-ambiguity handling.

    Checks 1:1, 2:1, and 1:2 ratios to handle beat tracker disagreements.
    """
    if t1 <= 0 or t2 <= 0:
        return 0.0

    ratios = [t1 / t2, (2.0 * t1) / t2, t1 / (2.0 * t2)]
    sims = [max(0.0, 1.0 - abs(r - 1.0)) for r in ratios]
    return float(max(sims))


def compute_pitch_similarity(e1: SegmentEmbedding, e2: SegmentEmbedding) -> float:
    """Compute pitch similarity between two segment embeddings."""
    return (
        W_CHROMA_MEAN * cosine_sim(e1.chroma_mean, e2.chroma_mean)
        + W_CHROMA_STD * cosine_sim(e1.chroma_std, e2.chroma_std)
    )


def compute_time_similarity(e1: SegmentEmbedding, e2: SegmentEmbedding) -> float:
    """Compute time/rhythm similarity between two segment embeddings."""
    return (
        W_TEMPO * tempo_sim(e1.tempo, e2.tempo)
        + W_ONSET_RATE * scalar_sim(e1.onset_rate, e2.onset_rate)
        + W_RHYTHM_FP * cosine_sim(e1.rhythm_fingerprint, e2.rhythm_fingerprint)
    )


def compute_loudness_similarity(e1: SegmentEmbedding, e2: SegmentEmbedding) -> float:
    """Compute loudness/energy similarity between two segment embeddings."""
    return (
        W_RMS_MEAN * scalar_sim(e1.rms_mean, e2.rms_mean)
        + W_RMS_STD * scalar_sim(e1.rms_std, e2.rms_std)
        + W_DYNAMIC_RANGE * scalar_sim(e1.dynamic_range, e2.dynamic_range)
        + W_ENERGY_ENV * cosine_sim(e1.energy_envelope, e2.energy_envelope)
    )


def compute_timbre_similarity(e1: SegmentEmbedding, e2: SegmentEmbedding) -> float:
    """Compute timbre similarity between two segment embeddings."""
    return (
        W_SC_MEAN * scalar_sim(e1.spectral_centroid_mean, e2.spectral_centroid_mean)
        + W_SB_MEAN * scalar_sim(e1.spectral_bandwidth_mean, e2.spectral_bandwidth_mean)
        + W_SF_MEAN * scalar_sim(e1.spectral_flatness_mean, e2.spectral_flatness_mean)
        + W_MFCC_MEAN * cosine_sim(e1.mfcc_mean, e2.mfcc_mean)
        + W_MFCC_STD * cosine_sim(e1.mfcc_std, e2.mfcc_std)
    )


def compute_segment_similarity(
    e1: SegmentEmbedding,
    e2: SegmentEmbedding,
) -> Dict[str, float]:
    """
    Compute full similarity breakdown between two segment embeddings.

    Returns dict with keys: overall, pitch, time, loudness, timbre
    """
    pitch = compute_pitch_similarity(e1, e2)
    time = compute_time_similarity(e1, e2)
    loudness = compute_loudness_similarity(e1, e2)
    timbre = compute_timbre_similarity(e1, e2)

    overall = (
        WEIGHT_PITCH * pitch
        + WEIGHT_TIME * time
        + WEIGHT_LOUDNESS * loudness
        + WEIGHT_TIMBRE * timbre
    )

    return {
        "overall": round(overall, 6),
        "pitch": round(pitch, 6),
        "time": round(time, 6),
        "loudness": round(loudness, 6),
        "timbre": round(timbre, 6),
    }


# =============================================================================
# VECTORIZED SIMILARITY (for batch operations)
# =============================================================================

def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Pairwise cosine similarity matrix between rows of A and B.

    Args:
        A: (n_a, d) feature matrix
        B: (n_b, d) feature matrix

    Returns:
        (n_a, n_b) similarity matrix, values clamped to [0, 1]
    """
    norms_a = np.linalg.norm(A, axis=1, keepdims=True)
    norms_b = np.linalg.norm(B, axis=1, keepdims=True)
    norms_a = np.maximum(norms_a, 1e-12)
    norms_b = np.maximum(norms_b, 1e-12)
    sim = (A / norms_a) @ (B / norms_b).T
    return np.clip(sim, 0.0, 1.0)


def scalar_sim_matrix(a_vec: np.ndarray, b_vec: np.ndarray) -> np.ndarray:
    """
    Pairwise scalar similarity matrix.

    Args:
        a_vec: (n_a,) values
        b_vec: (n_b,) values

    Returns:
        (n_a, n_b) similarity matrix
    """
    a = np.abs(a_vec[:, None].astype(np.float64))
    b = np.abs(b_vec[None, :].astype(np.float64))
    max_val = np.maximum(a, b)
    max_val = np.maximum(max_val, 1e-12)
    return 1.0 - np.abs(a - b) / max_val


def tempo_sim_matrix(tempos_a: np.ndarray, tempos_b: np.ndarray) -> np.ndarray:
    """
    Pairwise tempo similarity matrix with octave-ambiguity handling.

    Args:
        tempos_a: (n_a,) tempo values
        tempos_b: (n_b,) tempo values

    Returns:
        (n_a, n_b) similarity matrix
    """
    ta = tempos_a[:, None].astype(np.float64)
    tb = tempos_b[None, :].astype(np.float64)
    valid = (ta > 0) & (tb > 0)
    tb_safe = np.maximum(tb, 1e-10)

    r1 = np.where(valid, ta / tb_safe, 0.0)
    r2 = np.where(valid, (2.0 * ta) / tb_safe, 0.0)
    r3 = np.where(valid, ta / (2.0 * tb_safe), 0.0)

    s1 = np.maximum(0.0, 1.0 - np.abs(r1 - 1.0))
    s2 = np.maximum(0.0, 1.0 - np.abs(r2 - 1.0))
    s3 = np.maximum(0.0, 1.0 - np.abs(r3 - 1.0))

    return np.where(valid, np.maximum(s1, np.maximum(s2, s3)), 0.0)


# =============================================================================
# DYNAMIC SIMILARITY (trajectory and groove features)
# =============================================================================

def trajectory_sim(t1: np.ndarray, t2: np.ndarray) -> float:
    """
    Similarity between two trajectory vectors.

    Uses cosine similarity on the trajectories, clamped to [0, 1].
    Trajectories should have the same length (e.g., 16 sub-bins for 2s segments).
    """
    return cosine_sim(t1, t2)


def compute_energy_arc_similarity(d1: DynamicEmbedding, d2: DynamicEmbedding) -> float:
    """Compute energy arc similarity between two dynamic embeddings."""
    return trajectory_sim(d1.energy_trajectory, d2.energy_trajectory)


def compute_brightness_arc_similarity(d1: DynamicEmbedding, d2: DynamicEmbedding) -> float:
    """Compute brightness arc similarity between two dynamic embeddings."""
    return trajectory_sim(d1.brightness_trajectory, d2.brightness_trajectory)


def compute_onset_arc_similarity(d1: DynamicEmbedding, d2: DynamicEmbedding) -> float:
    """Compute onset density arc similarity between two dynamic embeddings."""
    return trajectory_sim(d1.onset_density_trajectory, d2.onset_density_trajectory)


def compute_pitch_motion_similarity(d1: DynamicEmbedding, d2: DynamicEmbedding) -> float:
    """Compute pitch motion (chroma flux) similarity between two dynamic embeddings."""
    return trajectory_sim(d1.chroma_flux_trajectory, d2.chroma_flux_trajectory)


def compute_band_onset_similarity(d1: DynamicEmbedding, d2: DynamicEmbedding) -> float:
    """
    Compute band-split onset similarity.

    Compares 4-band onset trajectories (low, low-mid, high-mid, high).
    """
    low_sim = trajectory_sim(d1.band_onset_low, d2.band_onset_low)
    low_mid_sim = trajectory_sim(d1.band_onset_low_mid, d2.band_onset_low_mid)
    high_mid_sim = trajectory_sim(d1.band_onset_high_mid, d2.band_onset_high_mid)
    high_sim = trajectory_sim(d1.band_onset_high, d2.band_onset_high)

    # Equal weighting across bands
    return (low_sim + low_mid_sim + high_mid_sim + high_sim) / 4.0


def compute_syncopation_similarity(d1: DynamicEmbedding, d2: DynamicEmbedding) -> float:
    """
    Compute syncopation similarity.

    Compares syncopation ratio and phase.
    """
    ratio_sim = scalar_sim(d1.syncopation_ratio, d2.syncopation_ratio)

    # Phase similarity: circular distance on [0, 1) phase
    phase_diff = abs(d1.syncopation_phase - d2.syncopation_phase)
    phase_diff = min(phase_diff, 1.0 - phase_diff)  # Circular wraparound
    phase_sim = 1.0 - 2.0 * phase_diff  # Map [0, 0.5] -> [1, 0]

    return 0.5 * ratio_sim + 0.5 * phase_sim


def compute_swing_similarity(d1: DynamicEmbedding, d2: DynamicEmbedding) -> float:
    """
    Compute swing/shuffle similarity.

    Compares swing median and IQR.
    """
    median_sim = scalar_sim(d1.swing_median, d2.swing_median)
    iqr_sim = scalar_sim(d1.swing_iqr, d2.swing_iqr)

    return 0.6 * median_sim + 0.4 * iqr_sim


def compute_groove_similarity(d1: DynamicEmbedding, d2: DynamicEmbedding) -> float:
    """
    Compute overall groove similarity.

    Combines band-onset, syncopation, and swing similarities.
    """
    band_onset = compute_band_onset_similarity(d1, d2)
    syncopation = compute_syncopation_similarity(d1, d2)
    swing = compute_swing_similarity(d1, d2)

    return (
        W_GROOVE_BAND_ONSET * band_onset
        + W_GROOVE_SYNCOPATION * syncopation
        + W_GROOVE_SWING * swing
    )


def compute_coupling_similarity(d1: DynamicEmbedding, d2: DynamicEmbedding) -> float:
    """
    Compute coupling similarity.

    Compares energy-brightness and onset-energy coupling coefficients.
    """
    eb_sim = scalar_sim(d1.energy_brightness_coupling, d2.energy_brightness_coupling)
    oe_sim = scalar_sim(d1.onset_energy_coupling, d2.onset_energy_coupling)

    return 0.5 * eb_sim + 0.5 * oe_sim


def compute_dynamic_segment_similarity(
    d1: DynamicEmbedding,
    d2: DynamicEmbedding,
) -> Dict[str, float]:
    """
    Compute full dynamic similarity breakdown between two dynamic embeddings.

    Returns dict with keys: overall, energy_arc, brightness_arc, onset_arc,
                           pitch_motion, groove, coupling
    """
    energy_arc = compute_energy_arc_similarity(d1, d2)
    brightness_arc = compute_brightness_arc_similarity(d1, d2)
    onset_arc = compute_onset_arc_similarity(d1, d2)
    pitch_motion = compute_pitch_motion_similarity(d1, d2)
    groove = compute_groove_similarity(d1, d2)
    coupling = compute_coupling_similarity(d1, d2)

    overall = (
        WEIGHT_DYN_ENERGY_ARC * energy_arc
        + WEIGHT_DYN_BRIGHTNESS_ARC * brightness_arc
        + WEIGHT_DYN_ONSET_ARC * onset_arc
        + WEIGHT_DYN_PITCH_MOTION * pitch_motion
        + WEIGHT_DYN_GROOVE * groove
        + WEIGHT_DYN_COUPLING * coupling
    )

    return {
        "overall": round(overall, 6),
        "energy_arc": round(energy_arc, 6),
        "brightness_arc": round(brightness_arc, 6),
        "onset_arc": round(onset_arc, 6),
        "pitch_motion": round(pitch_motion, 6),
        "groove": round(groove, 6),
        "coupling": round(coupling, 6),
    }


def compute_combined_similarity(
    static_similarity: float,
    dynamic_similarity: float,
    alpha: float = DEFAULT_STATIC_WEIGHT_ALPHA,
) -> float:
    """
    Compute combined similarity using geometric blend.

    Formula: Combined = (Static^alpha) * (Dynamic^(1-alpha))

    Args:
        static_similarity: Static embedding similarity [0, 1]
        dynamic_similarity: Dynamic embedding similarity [0, 1]
        alpha: Weight for static similarity (default 0.5)

    Returns:
        Combined similarity in [0, 1]

    Note:
        - When alpha = 1.0, returns static_similarity
        - When alpha = 0.0, returns dynamic_similarity
        - When alpha = 0.5, returns geometric mean
    """
    # Handle edge cases
    if static_similarity <= 0.0 or dynamic_similarity <= 0.0:
        return 0.0

    # Geometric blend
    return float(
        pow(static_similarity, alpha) * pow(dynamic_similarity, 1.0 - alpha)
    )


def compute_three_view_segment_similarity(
    e1: SegmentEmbedding,
    e2: SegmentEmbedding,
    d1: DynamicEmbedding,
    d2: DynamicEmbedding,
    alpha: float = DEFAULT_STATIC_WEIGHT_ALPHA,
) -> Dict[str, float]:
    """
    Compute all three similarity views for a segment pair.

    Args:
        e1, e2: Static embeddings for segment pair
        d1, d2: Dynamic embeddings for segment pair
        alpha: Weight for static component in combined similarity

    Returns:
        Dict with keys: static, dynamic, combined, and breakdowns
    """
    static_result = compute_segment_similarity(e1, e2)
    dynamic_result = compute_dynamic_segment_similarity(d1, d2)

    static_overall = static_result["overall"]
    dynamic_overall = dynamic_result["overall"]
    combined = compute_combined_similarity(static_overall, dynamic_overall, alpha)

    return {
        "static": static_overall,
        "dynamic": dynamic_overall,
        "combined": round(combined, 6),
        "static_breakdown": static_result,
        "dynamic_breakdown": dynamic_result,
    }


# =============================================================================
# VECTORIZED DYNAMIC SIMILARITY (for batch operations)
# =============================================================================

def trajectory_sim_matrix(
    A: np.ndarray,
    B: np.ndarray,
) -> np.ndarray:
    """
    Pairwise trajectory similarity matrix.

    Args:
        A: (n_a, trajectory_dim) matrix of trajectories
        B: (n_b, trajectory_dim) matrix of trajectories

    Returns:
        (n_a, n_b) similarity matrix using cosine similarity
    """
    return cosine_sim_matrix(A, B)


def syncopation_sim_matrix(
    ratios_a: np.ndarray,
    phases_a: np.ndarray,
    ratios_b: np.ndarray,
    phases_b: np.ndarray,
) -> np.ndarray:
    """
    Pairwise syncopation similarity matrix.

    Args:
        ratios_a, phases_a: (n_a,) syncopation ratio and phase values
        ratios_b, phases_b: (n_b,) syncopation ratio and phase values

    Returns:
        (n_a, n_b) similarity matrix
    """
    # Ratio similarity
    ratio_sim = scalar_sim_matrix(ratios_a, ratios_b)

    # Phase similarity (circular)
    pa = phases_a[:, None]
    pb = phases_b[None, :]
    phase_diff = np.abs(pa - pb)
    phase_diff = np.minimum(phase_diff, 1.0 - phase_diff)
    phase_sim = 1.0 - 2.0 * phase_diff

    return 0.5 * ratio_sim + 0.5 * phase_sim


def swing_sim_matrix(
    medians_a: np.ndarray,
    iqrs_a: np.ndarray,
    medians_b: np.ndarray,
    iqrs_b: np.ndarray,
) -> np.ndarray:
    """
    Pairwise swing similarity matrix.

    Args:
        medians_a, iqrs_a: (n_a,) swing median and IQR values
        medians_b, iqrs_b: (n_b,) swing median and IQR values

    Returns:
        (n_a, n_b) similarity matrix
    """
    median_sim = scalar_sim_matrix(medians_a, medians_b)
    iqr_sim = scalar_sim_matrix(iqrs_a, iqrs_b)

    return 0.6 * median_sim + 0.4 * iqr_sim


def combined_sim_matrix(
    static_sim: np.ndarray,
    dynamic_sim: np.ndarray,
    alpha: float = DEFAULT_STATIC_WEIGHT_ALPHA,
) -> np.ndarray:
    """
    Compute combined similarity matrix using geometric blend.

    Args:
        static_sim: (n_a, n_b) static similarity matrix
        dynamic_sim: (n_a, n_b) dynamic similarity matrix
        alpha: Weight for static component

    Returns:
        (n_a, n_b) combined similarity matrix
    """
    # Handle zeros
    static_safe = np.maximum(static_sim, 1e-12)
    dynamic_safe = np.maximum(dynamic_sim, 1e-12)

    combined = np.power(static_safe, alpha) * np.power(dynamic_safe, 1.0 - alpha)

    # Zero out where either input was zero
    combined = np.where(
        (static_sim > 0) & (dynamic_sim > 0),
        combined,
        0.0
    )

    return combined


# =============================================================================
# STATIC SIMILARITY v2: Key-aware harmony, vocal, instrument, literal
# =============================================================================

def key_compatibility_sim(key_a: int, key_b: int) -> float:
    """
    Similarity based on key relationship.

    Same key = 1.0
    Relative major/minor (e.g., C major and A minor) = 0.85
    Perfect fifth relation = 0.7
    Same tonic different mode = 0.6
    Otherwise based on circle-of-fifths distance.

    Args:
        key_a, key_b: 0-23 (0-11 major, 12-23 minor)

    Returns:
        float in [0, 1]
    """
    tonic_a = key_a % 12
    tonic_b = key_b % 12
    mode_a = 0 if key_a < 12 else 1  # 0=major, 1=minor
    mode_b = 0 if key_b < 12 else 1

    # Same key
    if key_a == key_b:
        return 1.0

    # Relative major/minor: minor tonic = major tonic + 9 (mod 12)
    relative_minor_offset = 9
    if mode_a != mode_b:
        if mode_a == 0:  # a is major, b is minor
            if tonic_b == (tonic_a + relative_minor_offset) % 12:
                return 0.85
        else:  # a is minor, b is major
            if tonic_a == (tonic_b + relative_minor_offset) % 12:
                return 0.85

    # Same tonic, different mode (parallel major/minor)
    if tonic_a == tonic_b and mode_a != mode_b:
        return 0.6

    # Circle of fifths distance (0-6 steps)
    fifth_dist = min(
        (tonic_a - tonic_b) % 12,
        (tonic_b - tonic_a) % 12,
    )
    # Map semitone distance to circle-of-fifths steps
    cof_steps = [0, 5, 2, 3, 4, 1, 6, 1, 4, 3, 2, 5]
    cof_dist = cof_steps[fifth_dist] if fifth_dist < 12 else 6

    # Map cof distance to similarity: 0 -> 1.0, 6 -> 0.1
    return max(0.1, 1.0 - cof_dist * 0.15)


def chroma_rotation_max_sim(chroma_a: np.ndarray, chroma_b: np.ndarray) -> float:
    """
    Best cosine similarity across all 12 chroma rotations.

    Finds the transposition of chroma_a that maximizes similarity with chroma_b.
    This is transposition-invariant by construction and does not depend on
    key estimation accuracy.

    Args:
        chroma_a, chroma_b: (12,) chroma vectors (raw, NOT key-relative)

    Returns:
        float in [0, 1]
    """
    best = 0.0
    for k in range(12):
        sim = cosine_sim(np.roll(chroma_a, -k), chroma_b)
        if sim > best:
            best = sim
    return best


def chroma_rotation_max_sim_matrix(
    chromas_a: np.ndarray, chromas_b: np.ndarray,
) -> np.ndarray:
    """
    Pairwise rotation-max chroma similarity matrix.

    For each pair (i, j), computes max cosine similarity across all 12
    rotations of chromas_a[i] against chromas_b[j].

    Args:
        chromas_a: (n_a, 12) raw chroma vectors
        chromas_b: (n_b, 12) raw chroma vectors

    Returns:
        (n_a, n_b) similarity matrix, values in [0, 1]
    """
    n_a = chromas_a.shape[0]
    n_b = chromas_b.shape[0]
    result = np.zeros((n_a, n_b), dtype=np.float64)
    for k in range(12):
        rotated = np.roll(chromas_a, -k, axis=1)
        sim_k = cosine_sim_matrix(rotated, chromas_b)
        np.maximum(result, sim_k, out=result)
    return result


def compute_harmony_similarity_single_scale(
    e1_kr: np.ndarray, e1_tonnetz: np.ndarray,
    e1_flux_mean: float, e1_flux_std: float, e1_key: int,
    e2_kr: np.ndarray, e2_tonnetz: np.ndarray,
    e2_flux_mean: float, e2_flux_std: float, e2_key: int,
    e1_chroma_raw: Optional[np.ndarray] = None,
    e2_chroma_raw: Optional[np.ndarray] = None,
    e1_key_confidence: Optional[float] = None,
    e2_key_confidence: Optional[float] = None,
) -> float:
    """
    Compute harmony similarity at a single scale.

    When raw chroma and key_confidence are provided, blends key-relative
    chroma similarity with rotation-search chroma similarity based on
    confidence. Low confidence -> more weight on rotation search, which
    is transposition-invariant without trusting key estimation.

    Formula:
    chroma_sim = avg_conf * cosine(kr_a, kr_b)
               + (1 - avg_conf) * rotation_max_sim(raw_a, raw_b)
    harmony = W_CHROMA_KEY_REL * chroma_sim
            + W_TONNETZ * cosine(tonnetz_a, tonnetz_b)
            + W_CHROMA_FLUX * scalar_sim_flux
            + W_KEY_COMPAT * key_compatibility_sim(key_a, key_b)
    """
    kr_sim = cosine_sim(e1_kr, e2_kr)

    # Blend key-relative with rotation search based on confidence
    if e1_chroma_raw is not None and e2_chroma_raw is not None:
        rot_sim = chroma_rotation_max_sim(e1_chroma_raw, e2_chroma_raw)
        conf_a = e1_key_confidence if e1_key_confidence is not None else 1.0
        conf_b = e2_key_confidence if e2_key_confidence is not None else 1.0
        avg_conf = (conf_a + conf_b) / 2.0
        chroma_sim = avg_conf * kr_sim + (1.0 - avg_conf) * rot_sim
    else:
        chroma_sim = kr_sim

    tonnetz_sim_val = cosine_sim(e1_tonnetz, e2_tonnetz)
    flux_sim = 0.5 * scalar_sim(e1_flux_mean, e2_flux_mean) + 0.5 * scalar_sim(e1_flux_std, e2_flux_std)
    key_sim = key_compatibility_sim(e1_key, e2_key)

    return (
        W_CHROMA_KEY_REL * chroma_sim
        + W_TONNETZ * tonnetz_sim_val
        + W_CHROMA_FLUX * flux_sim
        + W_KEY_COMPAT * key_sim
    )


def compute_vocal_similarity(e1: SegmentEmbedding, e2: SegmentEmbedding) -> float:
    """
    Compute vocal similarity between two v2 segment embeddings.

    Falls back to 0.5 if either embedding lacks v2 vocal features.
    """
    if e1.vocal_presence is None or e2.vocal_presence is None:
        return 0.5  # Neutral fallback

    presence_sim = scalar_sim(e1.vocal_presence, e2.vocal_presence)
    timbre_sim_val = cosine_sim(e1.vocal_timbre_embedding, e2.vocal_timbre_embedding)

    return W_VOCAL_PRESENCE * presence_sim + W_VOCAL_TIMBRE * timbre_sim_val


def compute_instrument_similarity(e1: SegmentEmbedding, e2: SegmentEmbedding) -> float:
    """
    Compute instrumentation (band-split timbre) similarity.

    Falls back to legacy timbre_similarity if v2 features missing.
    """
    if e1.band_timbre_low is None or e2.band_timbre_low is None:
        return compute_timbre_similarity(e1, e2)  # Legacy fallback

    low_sim = cosine_sim(e1.band_timbre_low, e2.band_timbre_low)
    mid_sim = cosine_sim(e1.band_timbre_mid, e2.band_timbre_mid)
    high_sim = cosine_sim(e1.band_timbre_high, e2.band_timbre_high)
    hr_sim = scalar_sim(e1.harmonic_ratio, e2.harmonic_ratio)

    return (
        W_BAND_LOW * low_sim
        + W_BAND_MID * mid_sim
        + W_BAND_HIGH * high_sim
        + W_HARMONIC_RATIO * hr_sim
    )


def compute_static_similarity_v2(
    e1: SegmentEmbedding,
    e2: SegmentEmbedding,
    literal_sim: float = 0.0,
) -> Dict[str, float]:
    """
    Compute v2 static similarity between two segment embeddings.

    Uses weight renormalization: if a sub-feature is missing for either
    segment, that component is excluded and remaining weights are
    renormalized to sum to 1.0. Applies MIN_STATIC_SIMILARITY_FLOOR
    when any evidence exists.

    Returns dict with keys: overall, harmony, vocal, instrument, literal
    """
    harmony_val = None
    vocal_val = None
    instrument_val = None

    # Harmony at 2s scale with confidence-based rotation search
    if e1.chroma_key_relative is not None and e2.chroma_key_relative is not None:
        harmony_val = compute_harmony_similarity_single_scale(
            e1.chroma_key_relative, e1.tonnetz_mean,
            e1.chroma_flux_mean, e1.chroma_flux_std, e1.key_index,
            e2.chroma_key_relative, e2.tonnetz_mean,
            e2.chroma_flux_mean, e2.chroma_flux_std, e2.key_index,
            e1_chroma_raw=e1.chroma_mean, e2_chroma_raw=e2.chroma_mean,
            e1_key_confidence=e1.key_confidence, e2_key_confidence=e2.key_confidence,
        )
    elif e1.chroma_mean is not None and e2.chroma_mean is not None:
        # No v2 harmony but have raw chroma: use rotation search directly
        harmony_val = chroma_rotation_max_sim(e1.chroma_mean, e2.chroma_mean)

    # Vocal
    if e1.vocal_presence is not None and e2.vocal_presence is not None:
        vocal_val = compute_vocal_similarity(e1, e2)

    # Instrument
    if e1.band_timbre_low is not None and e2.band_timbre_low is not None:
        instrument_val = compute_instrument_similarity(e1, e2)

    # Build weighted sum with renormalization for available components
    available = []
    if harmony_val is not None:
        available.append((WEIGHT_HARMONY, harmony_val))
    if vocal_val is not None:
        available.append((WEIGHT_VOCAL, vocal_val))
    if instrument_val is not None:
        available.append((WEIGHT_INSTRUMENT, instrument_val))
    # Literal is always available (default 0.0 when no fingerprint overlap)
    available.append((WEIGHT_LITERAL, literal_sim))

    total_weight = sum(w for w, _ in available)
    if total_weight > 0:
        overall = sum(w * v for w, v in available) / total_weight
    else:
        overall = 0.0

    # Floor: if any real evidence exists, don't return below floor
    if len(available) > 1 and overall < MIN_STATIC_SIMILARITY_FLOOR:
        overall = MIN_STATIC_SIMILARITY_FLOOR

    return {
        "overall": round(overall, 6),
        "harmony": round(harmony_val if harmony_val is not None else 0.0, 6),
        "vocal": round(vocal_val if vocal_val is not None else 0.0, 6),
        "instrument": round(instrument_val if instrument_val is not None else 0.0, 6),
        "literal": round(literal_sim, 6),
    }


# =============================================================================
# VECTORIZED v2 SIMILARITY
# =============================================================================

def key_compatibility_sim_matrix(keys_a: np.ndarray, keys_b: np.ndarray) -> np.ndarray:
    """
    Pairwise key compatibility matrix.

    Args:
        keys_a: (n_a,) key indices
        keys_b: (n_b,) key indices

    Returns:
        (n_a, n_b) similarity matrix
    """
    n_a, n_b = len(keys_a), len(keys_b)
    result = np.zeros((n_a, n_b), dtype=np.float64)
    for i in range(n_a):
        for j in range(n_b):
            result[i, j] = key_compatibility_sim(int(keys_a[i]), int(keys_b[j]))
    return result


def compute_v2_similarity_matrices(
    fa: Dict[str, np.ndarray],
    fb: Dict[str, np.ndarray],
    literal_mat: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute v2 pairwise similarity matrices.

    Args:
        fa, fb: Feature dicts from _build_v2_feature_arrays
        literal_mat: (n_a, n_b) literal similarity matrix (or None -> zeros)

    Returns:
        (overall_mat, harmony_mat, vocal_mat, instrument_mat, literal_mat_out)
    """
    # Harmony (2s scale only -- multi-scale blended in scorer)
    harmony_mat = (
        W_CHROMA_KEY_REL * cosine_sim_matrix(fa["chroma_key_relative"], fb["chroma_key_relative"])
        + W_TONNETZ * cosine_sim_matrix(fa["tonnetz_mean"], fb["tonnetz_mean"])
        + W_CHROMA_FLUX * (
            0.5 * scalar_sim_matrix(fa["chroma_flux_mean"], fb["chroma_flux_mean"])
            + 0.5 * scalar_sim_matrix(fa["chroma_flux_std"], fb["chroma_flux_std"])
        )
        + W_KEY_COMPAT * key_compatibility_sim_matrix(fa["key_index"], fb["key_index"])
    )

    # Vocal
    vocal_mat = (
        W_VOCAL_PRESENCE * scalar_sim_matrix(fa["vocal_presence"], fb["vocal_presence"])
        + W_VOCAL_TIMBRE * cosine_sim_matrix(fa["vocal_timbre"], fb["vocal_timbre"])
    )

    # Instrument
    instrument_mat = (
        W_BAND_LOW * cosine_sim_matrix(fa["band_low"], fb["band_low"])
        + W_BAND_MID * cosine_sim_matrix(fa["band_mid"], fb["band_mid"])
        + W_BAND_HIGH * cosine_sim_matrix(fa["band_high"], fb["band_high"])
        + W_HARMONIC_RATIO * scalar_sim_matrix(fa["harmonic_ratio"], fb["harmonic_ratio"])
    )

    # Literal
    if literal_mat is None:
        n_a = fa["chroma_key_relative"].shape[0]
        n_b = fb["chroma_key_relative"].shape[0]
        literal_mat_out = np.zeros((n_a, n_b), dtype=np.float64)
    else:
        literal_mat_out = literal_mat

    # Overall
    overall_mat = (
        WEIGHT_HARMONY * harmony_mat
        + WEIGHT_VOCAL * vocal_mat
        + WEIGHT_INSTRUMENT * instrument_mat
        + WEIGHT_LITERAL * literal_mat_out
    )

    return overall_mat, harmony_mat, vocal_mat, instrument_mat, literal_mat_out


# =============================================================================
# STATIC FALLBACK: Track-level materials similarity
# =============================================================================

def build_track_static_summary_v2(
    embeddings: List[SegmentEmbedding],
    fingerprints: Optional[List[ConstellationFingerprint]] = None,
) -> TrackStaticSummaryV2:
    """
    Build a track-level static summary from non-silent v2 segment embeddings.

    Aggregates per-segment features into track-level means. Only includes
    segments that have v2 features (chroma_key_relative is not None).

    Args:
        embeddings: All segment embeddings for this track
        fingerprints: Optional fingerprints for literal hash union

    Returns:
        TrackStaticSummaryV2 with aggregated features
    """
    if not embeddings:
        return TrackStaticSummaryV2(track_id="unknown", n_segments_used=0)

    track_id = embeddings[0].track_id

    # Filter to non-silent segments with v2 features
    v2_embs = [e for e in embeddings if e.chroma_key_relative is not None]

    if not v2_embs:
        # Fall back to any embeddings with chroma_mean for rotation search
        return TrackStaticSummaryV2(track_id=track_id, n_segments_used=0)

    n = len(v2_embs)

    # Harmony: mean over segments
    mean_kr = np.mean([e.chroma_key_relative for e in v2_embs], axis=0)
    mean_tonnetz = np.mean([e.tonnetz_mean for e in v2_embs
                            if e.tonnetz_mean is not None], axis=0) \
        if any(e.tonnetz_mean is not None for e in v2_embs) else None
    flux_vals = [e.chroma_flux_mean for e in v2_embs if e.chroma_flux_mean is not None]
    mean_flux = float(np.mean(flux_vals)) if flux_vals else None

    # Estimated key: mode (most common) key across segments
    key_counts: Dict[int, int] = {}
    conf_sum = 0.0
    conf_n = 0
    for e in v2_embs:
        if e.key_index is not None:
            key_counts[e.key_index] = key_counts.get(e.key_index, 0) + 1
            if e.key_confidence is not None:
                conf_sum += e.key_confidence
                conf_n += 1
    estimated_key = max(key_counts, key=key_counts.get) if key_counts else None
    mean_key_conf = conf_sum / conf_n if conf_n > 0 else None

    # Vocal
    vp_vals = [e.vocal_presence for e in v2_embs if e.vocal_presence is not None]
    mean_vp = float(np.mean(vp_vals)) if vp_vals else None
    vt_vals = [e.vocal_timbre_embedding for e in v2_embs
               if e.vocal_timbre_embedding is not None]
    mean_vt = np.mean(vt_vals, axis=0) if vt_vals else None

    # Instrument
    bl_vals = [e.band_timbre_low for e in v2_embs if e.band_timbre_low is not None]
    mean_bl = np.mean(bl_vals, axis=0) if bl_vals else None
    bm_vals = [e.band_timbre_mid for e in v2_embs if e.band_timbre_mid is not None]
    mean_bm = np.mean(bm_vals, axis=0) if bm_vals else None
    bh_vals = [e.band_timbre_high for e in v2_embs if e.band_timbre_high is not None]
    mean_bh = np.mean(bh_vals, axis=0) if bh_vals else None
    hr_vals = [e.harmonic_ratio for e in v2_embs if e.harmonic_ratio is not None]
    mean_hr = float(np.mean(hr_vals)) if hr_vals else None

    # Literal: union of all hash values across fingerprints
    hash_set: Set[int] = set()
    if fingerprints:
        for fp in fingerprints:
            for _, h in fp.hashes:
                hash_set.add(h)

    return TrackStaticSummaryV2(
        track_id=track_id,
        mean_chroma_key_relative=mean_kr,
        mean_tonnetz=mean_tonnetz,
        mean_chroma_flux=mean_flux,
        estimated_key=estimated_key,
        key_confidence=mean_key_conf,
        mean_vocal_presence=mean_vp,
        mean_vocal_timbre=mean_vt,
        mean_band_timbre_low=mean_bl,
        mean_band_timbre_mid=mean_bm,
        mean_band_timbre_high=mean_bh,
        mean_harmonic_ratio=mean_hr,
        hash_set=hash_set,
        n_segments_used=n,
    )


def compute_static_fallback_similarity(
    summary_a: TrackStaticSummaryV2,
    summary_b: TrackStaticSummaryV2,
) -> Dict[str, float]:
    """
    Compute track-level static fallback similarity from two TrackStaticSummaryV2.

    This does NOT require segment alignment or MNN matches. It compares
    aggregated track-level features directly.

    Uses FALLBACK_WEIGHT_* constants with renormalization for missing features.
    No coverage penalty is applied.

    Returns:
        Dict with keys: overall, harmony, vocal, instrument, literal
    """
    harmony_val = None
    vocal_val = None
    instrument_val = None
    literal_val = 0.0

    # Harmony
    if (summary_a.mean_chroma_key_relative is not None
            and summary_b.mean_chroma_key_relative is not None):
        # Key-relative chroma cosine
        kr_sim = cosine_sim(summary_a.mean_chroma_key_relative,
                            summary_b.mean_chroma_key_relative)

        # Tonnetz
        tonnetz_sim_val = 0.5  # neutral default
        if summary_a.mean_tonnetz is not None and summary_b.mean_tonnetz is not None:
            tonnetz_sim_val = cosine_sim(summary_a.mean_tonnetz, summary_b.mean_tonnetz)

        # Chroma flux
        flux_sim = 0.5  # neutral default
        if summary_a.mean_chroma_flux is not None and summary_b.mean_chroma_flux is not None:
            flux_sim = scalar_sim(summary_a.mean_chroma_flux, summary_b.mean_chroma_flux)

        # Key compatibility
        key_sim = 0.5  # neutral default
        if summary_a.estimated_key is not None and summary_b.estimated_key is not None:
            key_sim = key_compatibility_sim(summary_a.estimated_key, summary_b.estimated_key)

        harmony_val = (
            W_CHROMA_KEY_REL * kr_sim
            + W_TONNETZ * tonnetz_sim_val
            + W_CHROMA_FLUX * flux_sim
            + W_KEY_COMPAT * key_sim
        )

    # Vocal
    if (summary_a.mean_vocal_presence is not None
            and summary_b.mean_vocal_presence is not None):
        presence_sim = scalar_sim(summary_a.mean_vocal_presence,
                                  summary_b.mean_vocal_presence)
        timbre_sim_val = 0.5
        if summary_a.mean_vocal_timbre is not None and summary_b.mean_vocal_timbre is not None:
            timbre_sim_val = cosine_sim(summary_a.mean_vocal_timbre,
                                       summary_b.mean_vocal_timbre)
        vocal_val = W_VOCAL_PRESENCE * presence_sim + W_VOCAL_TIMBRE * timbre_sim_val

    # Instrument
    if (summary_a.mean_band_timbre_low is not None
            and summary_b.mean_band_timbre_low is not None):
        low_sim = cosine_sim(summary_a.mean_band_timbre_low,
                             summary_b.mean_band_timbre_low)
        mid_sim = 0.5
        if summary_a.mean_band_timbre_mid is not None and summary_b.mean_band_timbre_mid is not None:
            mid_sim = cosine_sim(summary_a.mean_band_timbre_mid,
                                 summary_b.mean_band_timbre_mid)
        high_sim = 0.5
        if summary_a.mean_band_timbre_high is not None and summary_b.mean_band_timbre_high is not None:
            high_sim = cosine_sim(summary_a.mean_band_timbre_high,
                                  summary_b.mean_band_timbre_high)
        hr_sim = 0.5
        if summary_a.mean_harmonic_ratio is not None and summary_b.mean_harmonic_ratio is not None:
            hr_sim = scalar_sim(summary_a.mean_harmonic_ratio,
                                summary_b.mean_harmonic_ratio)
        instrument_val = (
            W_BAND_LOW * low_sim
            + W_BAND_MID * mid_sim
            + W_BAND_HIGH * high_sim
            + W_HARMONIC_RATIO * hr_sim
        )

    # Literal: hash set intersection / min cardinality
    if summary_a.hash_set and summary_b.hash_set:
        intersection = len(summary_a.hash_set & summary_b.hash_set)
        min_card = min(len(summary_a.hash_set), len(summary_b.hash_set))
        literal_val = intersection / max(min_card, 1) if min_card > 0 else 0.0

    # Build weighted sum with renormalization
    available = []
    if harmony_val is not None:
        available.append((FALLBACK_WEIGHT_HARMONY, harmony_val))
    if vocal_val is not None:
        available.append((FALLBACK_WEIGHT_VOCAL, vocal_val))
    if instrument_val is not None:
        available.append((FALLBACK_WEIGHT_INSTRUMENT, instrument_val))
    available.append((FALLBACK_WEIGHT_LITERAL, literal_val))

    total_weight = sum(w for w, _ in available)
    if total_weight > 0:
        overall = sum(w * v for w, v in available) / total_weight
    else:
        overall = 0.0

    return {
        "overall": round(overall, 6),
        "harmony": round(harmony_val if harmony_val is not None else 0.0, 6),
        "vocal": round(vocal_val if vocal_val is not None else 0.0, 6),
        "instrument": round(instrument_val if instrument_val is not None else 0.0, 6),
        "literal": round(literal_val, 6),
    }
