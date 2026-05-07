"""
Track-level vibe descriptor generation.

Creates a fixed 128-dimensional descriptor for each track by aggregating
dynamic embeddings. Used for Level 1 vibe retrieval lane.

Descriptor components (128 total):
- energy_arc_summary: 16 dims
- brightness_arc_summary: 16 dims
- onset_arc_summary: 16 dims
- pitch_motion_summary: 16 dims
- groove_summary: 32 dims (8 per band + 8 syncopation/swing)
- coupling_summary: 16 dims
- tempo_summary: 16 dims

All components are normalized to unit L2 norm before concatenation.

INVARIANT: This algorithm must not change without incrementing
VIBE_DESCRIPTOR_VERSION.
"""

from typing import List
import numpy as np

from .models import DynamicEmbedding, TrackVibeDescriptor
from .constants import VIBE_DESCRIPTOR_VERSION


def normalize_vector(v: np.ndarray) -> np.ndarray:
    """Normalize vector to unit L2 norm. Returns zeros if degenerate."""
    norm = np.linalg.norm(v)
    if norm < 1e-10:
        return np.zeros_like(v, dtype=np.float64)
    return v / norm


def resample_to_length(v: np.ndarray, target_length: int) -> np.ndarray:
    """Resample vector to target length via linear interpolation."""
    if len(v) == 0:
        return np.zeros(target_length, dtype=np.float64)
    if len(v) == target_length:
        return v.copy()
    x_old = np.linspace(0, 1, len(v))
    x_new = np.linspace(0, 1, target_length)
    return np.interp(x_new, x_old, v)


def summarize_trajectory_distribution(
    trajectories: List[np.ndarray],
    summary_dim: int,
) -> np.ndarray:
    """
    Summarize a list of trajectories into a fixed-length descriptor.

    Uses quantile-based summary:
    - Stack all trajectories
    - Compute percentiles across segments at each time position
    - Resample to summary_dim

    Returns:
        summary vector of shape (summary_dim,)
    """
    if not trajectories or all(len(t) == 0 for t in trajectories):
        return np.zeros(summary_dim, dtype=np.float64)

    # Ensure all trajectories have same length
    max_len = max(len(t) for t in trajectories)
    aligned = [resample_to_length(t, max_len) for t in trajectories]
    stacked = np.array(aligned)  # (n_segments, max_len)

    # Compute percentiles at each time position
    # Use 10th, 50th (median), and 90th percentiles
    p10 = np.percentile(stacked, 10, axis=0)
    p50 = np.percentile(stacked, 50, axis=0)
    p90 = np.percentile(stacked, 90, axis=0)

    # Combine: median trajectory with range info
    # Allocate: summary_dim//2 for median, summary_dim//4 for p10, summary_dim//4 for p90
    median_dim = summary_dim // 2
    range_dim = summary_dim // 4

    median_resampled = resample_to_length(p50, median_dim)
    p10_resampled = resample_to_length(p10, range_dim)
    p90_resampled = resample_to_length(p90, range_dim)

    # Concatenate
    summary = np.concatenate([median_resampled, p10_resampled, p90_resampled])

    # Pad or trim to exact summary_dim
    if len(summary) < summary_dim:
        summary = np.pad(summary, (0, summary_dim - len(summary)), mode='constant')
    else:
        summary = summary[:summary_dim]

    return summary.astype(np.float64)


def summarize_scalar_distribution(
    values: List[float],
    summary_dim: int,
) -> np.ndarray:
    """
    Summarize scalar values into a histogram-like descriptor.

    Returns:
        summary vector of shape (summary_dim,)
    """
    if not values:
        return np.zeros(summary_dim, dtype=np.float64)

    values = np.array(values, dtype=np.float64)

    # Compute statistics
    mean_val = np.mean(values)
    std_val = np.std(values)
    min_val = np.min(values)
    max_val = np.max(values)

    # Compute histogram bins
    n_hist_bins = summary_dim - 4  # Reserve 4 for stats
    if n_hist_bins < 1:
        n_hist_bins = 1

    # Normalize to [0, 1] range for histogram
    val_range = max_val - min_val
    if val_range < 1e-10:
        hist = np.zeros(n_hist_bins, dtype=np.float64)
        hist[n_hist_bins // 2] = 1.0  # All values same, peak at center
    else:
        values_norm = (values - min_val) / val_range
        hist, _ = np.histogram(values_norm, bins=n_hist_bins, range=(0, 1))
        hist = hist.astype(np.float64)
        # Normalize histogram
        if hist.sum() > 0:
            hist = hist / hist.sum()

    # Combine: [mean, std, min, max] + histogram
    summary = np.concatenate([
        np.array([mean_val, std_val, min_val, max_val]),
        hist
    ])

    # Pad or trim to exact summary_dim
    if len(summary) < summary_dim:
        summary = np.pad(summary, (0, summary_dim - len(summary)), mode='constant')
    else:
        summary = summary[:summary_dim]

    return summary.astype(np.float64)


def compute_groove_summary(
    dynamic_embeddings: List[DynamicEmbedding],
) -> np.ndarray:
    """
    Compute groove summary (32 dims).

    Structure:
    - Band onset summaries: 4 bands x 4 dims each = 16 dims
    - Syncopation summary: 8 dims
    - Swing summary: 8 dims
    """
    if not dynamic_embeddings:
        return np.zeros(32, dtype=np.float64)

    # Collect band onset trajectories
    low_traj = [e.band_onset_low for e in dynamic_embeddings]
    low_mid_traj = [e.band_onset_low_mid for e in dynamic_embeddings]
    high_mid_traj = [e.band_onset_high_mid for e in dynamic_embeddings]
    high_traj = [e.band_onset_high for e in dynamic_embeddings]

    # Summarize each band (4 dims each)
    low_summary = summarize_trajectory_distribution(low_traj, 4)
    low_mid_summary = summarize_trajectory_distribution(low_mid_traj, 4)
    high_mid_summary = summarize_trajectory_distribution(high_mid_traj, 4)
    high_summary = summarize_trajectory_distribution(high_traj, 4)

    # Syncopation summary (8 dims)
    sync_ratios = [e.syncopation_ratio for e in dynamic_embeddings]
    sync_phases = [e.syncopation_phase for e in dynamic_embeddings]
    sync_summary = np.concatenate([
        summarize_scalar_distribution(sync_ratios, 4),
        summarize_scalar_distribution(sync_phases, 4),
    ])

    # Swing summary (8 dims)
    swing_medians = [e.swing_median for e in dynamic_embeddings]
    swing_iqrs = [e.swing_iqr for e in dynamic_embeddings]
    swing_summary = np.concatenate([
        summarize_scalar_distribution(swing_medians, 4),
        summarize_scalar_distribution(swing_iqrs, 4),
    ])

    return np.concatenate([
        low_summary, low_mid_summary, high_mid_summary, high_summary,
        sync_summary, swing_summary
    ])


def compute_coupling_summary(
    dynamic_embeddings: List[DynamicEmbedding],
) -> np.ndarray:
    """
    Compute coupling summary (16 dims).

    Structure:
    - Energy-brightness coupling distribution: 8 dims
    - Onset-energy coupling distribution: 8 dims
    """
    if not dynamic_embeddings:
        return np.zeros(16, dtype=np.float64)

    eb_couplings = [e.energy_brightness_coupling for e in dynamic_embeddings]
    oe_couplings = [e.onset_energy_coupling for e in dynamic_embeddings]

    eb_summary = summarize_scalar_distribution(eb_couplings, 8)
    oe_summary = summarize_scalar_distribution(oe_couplings, 8)

    return np.concatenate([eb_summary, oe_summary])


def compute_tempo_summary(
    dynamic_embeddings: List[DynamicEmbedding],
) -> np.ndarray:
    """
    Compute tempo summary (16 dims).

    Structure:
    - Tempo distribution histogram: 12 dims (covering 40-240 BPM)
    - Tempo confidence stats: 4 dims
    """
    if not dynamic_embeddings:
        return np.zeros(16, dtype=np.float64)

    # Filter valid tempos
    valid_embeddings = [e for e in dynamic_embeddings if e.estimated_tempo > 0]

    if not valid_embeddings:
        return np.zeros(16, dtype=np.float64)

    tempos = np.array([e.estimated_tempo for e in valid_embeddings])
    confidences = [e.tempo_confidence for e in valid_embeddings]

    # Tempo histogram (40-240 BPM in 12 bins, ~17 BPM per bin)
    hist, _ = np.histogram(tempos, bins=12, range=(40, 240))
    hist = hist.astype(np.float64)
    if hist.sum() > 0:
        hist = hist / hist.sum()

    # Confidence stats
    conf_summary = summarize_scalar_distribution(confidences, 4)

    return np.concatenate([hist, conf_summary])


def generate_track_vibe_descriptor(
    track_id: str,
    dynamic_embeddings: List[DynamicEmbedding],
) -> TrackVibeDescriptor:
    """
    Generate the 128-dimensional vibe descriptor for a track.

    Args:
        track_id: Track identifier
        dynamic_embeddings: List of dynamic embeddings for all segments

    Returns:
        TrackVibeDescriptor with full 128-dim descriptor and components
    """
    # Filter to base 2s embeddings only for consistency
    base_embeddings = [e for e in dynamic_embeddings if e.window_size_sec <= 2.0]

    if not base_embeddings:
        # Return zero descriptor if no embeddings
        return TrackVibeDescriptor.create(
            track_id=track_id,
            version=VIBE_DESCRIPTOR_VERSION,
            descriptor=np.zeros(128, dtype=np.float64),
            energy_arc_summary=np.zeros(16, dtype=np.float64),
            brightness_arc_summary=np.zeros(16, dtype=np.float64),
            onset_arc_summary=np.zeros(16, dtype=np.float64),
            pitch_motion_summary=np.zeros(16, dtype=np.float64),
            groove_summary=np.zeros(32, dtype=np.float64),
            coupling_summary=np.zeros(16, dtype=np.float64),
            tempo_summary=np.zeros(16, dtype=np.float64),
        )

    # Collect trajectories
    energy_trajectories = [e.energy_trajectory for e in base_embeddings]
    brightness_trajectories = [e.brightness_trajectory for e in base_embeddings]
    onset_trajectories = [e.onset_density_trajectory for e in base_embeddings]
    chroma_flux_trajectories = [e.chroma_flux_trajectory for e in base_embeddings]

    # Compute summaries (16 dims each)
    energy_arc_summary = summarize_trajectory_distribution(energy_trajectories, 16)
    brightness_arc_summary = summarize_trajectory_distribution(brightness_trajectories, 16)
    onset_arc_summary = summarize_trajectory_distribution(onset_trajectories, 16)
    pitch_motion_summary = summarize_trajectory_distribution(chroma_flux_trajectories, 16)

    # Groove summary (32 dims)
    groove_summary = compute_groove_summary(base_embeddings)

    # Coupling summary (16 dims)
    coupling_summary = compute_coupling_summary(base_embeddings)

    # Tempo summary (16 dims)
    tempo_summary = compute_tempo_summary(base_embeddings)

    # Normalize each component
    energy_arc_summary = normalize_vector(energy_arc_summary)
    brightness_arc_summary = normalize_vector(brightness_arc_summary)
    onset_arc_summary = normalize_vector(onset_arc_summary)
    pitch_motion_summary = normalize_vector(pitch_motion_summary)
    groove_summary = normalize_vector(groove_summary)
    coupling_summary = normalize_vector(coupling_summary)
    tempo_summary = normalize_vector(tempo_summary)

    # Concatenate to form full descriptor
    descriptor = np.concatenate([
        energy_arc_summary,      # 16
        brightness_arc_summary,  # 16
        onset_arc_summary,       # 16
        pitch_motion_summary,    # 16
        groove_summary,          # 32
        coupling_summary,        # 16
        tempo_summary,           # 16
    ])  # Total: 128

    # Final normalization of full descriptor
    descriptor = normalize_vector(descriptor)

    return TrackVibeDescriptor.create(
        track_id=track_id,
        version=VIBE_DESCRIPTOR_VERSION,
        descriptor=descriptor,
        energy_arc_summary=energy_arc_summary,
        brightness_arc_summary=brightness_arc_summary,
        onset_arc_summary=onset_arc_summary,
        pitch_motion_summary=pitch_motion_summary,
        groove_summary=groove_summary,
        coupling_summary=coupling_summary,
        tempo_summary=tempo_summary,
    )
