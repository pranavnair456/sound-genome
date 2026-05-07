"""
Dynamic feature extraction module.

Extracts time-evolving behavior features:
- Trajectory features (energy, brightness, onset density, pitch motion)
- Band-split onset strength
- Groove descriptors (syncopation, swing)
- Coupling features (cross-feature correlations)

INVARIANT: These algorithms must not change without incrementing
DYNAMIC_EMBEDDING_VERSION. Any change invalidates stored dynamic embeddings.
"""

from typing import List, Tuple, Optional
from dataclasses import dataclass
import numpy as np
import librosa
from scipy import signal
from scipy.stats import iqr

from .constants import (
    TARGET_SR,
    HOP_LENGTH,
    N_FFT,
    N_CHROMA,
    DYNAMIC_SUBBINS_2S,
    DYNAMIC_SUBBINS_16S,
    DYNAMIC_SUBBINS_32S,
    BAND_FREQ_LOW,
    BAND_FREQ_LOW_MID,
    BAND_FREQ_HIGH_MID,
    N_FREQUENCY_BANDS,
    SYNCOPATION_GRID_SUBDIVISION,
    SYNCOPATION_PHASE_SEARCH_STEPS,
    MIN_TEMPO_BPM,
    MAX_TEMPO_BPM,
    SWING_SUBDIVISION,
)


@dataclass
class DynamicFeatures:
    """Container for extracted dynamic features."""
    # Trajectory features (all n_subbins length)
    energy_trajectory: np.ndarray
    brightness_trajectory: np.ndarray
    onset_density_trajectory: np.ndarray
    chroma_flux_trajectory: np.ndarray

    # Band-split onset strength trajectories (4 bands, each n_subbins)
    band_onset_low: np.ndarray
    band_onset_low_mid: np.ndarray
    band_onset_high_mid: np.ndarray
    band_onset_high: np.ndarray

    # Groove descriptors
    syncopation_ratio: float
    syncopation_phase: float
    swing_median: float
    swing_iqr: float

    # Coupling features
    energy_brightness_coupling: float
    onset_energy_coupling: float

    # Tempo info
    estimated_tempo: float
    tempo_confidence: float


def get_subbin_count(window_size_sec: float) -> int:
    """Get the number of sub-bins for a given window size."""
    if window_size_sec <= 2.0:
        return DYNAMIC_SUBBINS_2S
    elif window_size_sec <= 16.0:
        return DYNAMIC_SUBBINS_16S
    else:
        return DYNAMIC_SUBBINS_32S


def compute_frame_features(
    y: np.ndarray,
    sr: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute frame-level features needed for dynamic extraction.

    Returns:
        (rms, spectral_centroid, onset_strength, chroma, S_full)
    """
    # RMS energy
    rms = librosa.feature.rms(y=y, hop_length=HOP_LENGTH, frame_length=N_FFT)[0]

    # Spectral centroid (brightness)
    spectral_centroid = librosa.feature.spectral_centroid(
        y=y, sr=sr, hop_length=HOP_LENGTH, n_fft=N_FFT
    )[0]

    # Onset strength
    onset_strength = librosa.onset.onset_strength(
        y=y, sr=sr, hop_length=HOP_LENGTH
    )

    # Chroma for flux computation
    chroma = librosa.feature.chroma_stft(
        y=y, sr=sr, hop_length=HOP_LENGTH, n_fft=N_FFT
    )

    # Full spectrogram for band-split
    S = np.abs(librosa.stft(y=y, n_fft=N_FFT, hop_length=HOP_LENGTH))

    return rms, spectral_centroid, onset_strength, chroma, S


def aggregate_to_subbins(
    frame_values: np.ndarray,
    n_subbins: int,
) -> np.ndarray:
    """
    Aggregate frame-level values to fixed-length sub-bins.

    Uses mean aggregation within each sub-bin.
    """
    n_frames = len(frame_values)
    if n_frames == 0:
        return np.zeros(n_subbins, dtype=np.float64)

    if n_frames < n_subbins:
        # Upsample via linear interpolation
        x_old = np.linspace(0, 1, n_frames)
        x_new = np.linspace(0, 1, n_subbins)
        return np.interp(x_new, x_old, frame_values).astype(np.float64)

    # Downsample via binned mean
    result = np.zeros(n_subbins, dtype=np.float64)
    frames_per_bin = n_frames / n_subbins

    for i in range(n_subbins):
        start_frame = int(i * frames_per_bin)
        end_frame = int((i + 1) * frames_per_bin)
        if start_frame < end_frame:
            result[i] = np.mean(frame_values[start_frame:end_frame])

    return result


def compute_chroma_flux(
    chroma: np.ndarray,
    n_subbins: int,
) -> np.ndarray:
    """
    Compute chroma flux trajectory (pitch motion proxy).

    Chroma flux = sum of absolute changes in chroma bins between frames.
    """
    if chroma.shape[1] < 2:
        return np.zeros(n_subbins, dtype=np.float64)

    # Frame-to-frame chroma difference
    chroma_diff = np.abs(np.diff(chroma, axis=1))
    chroma_flux = np.sum(chroma_diff, axis=0)  # Sum across chroma bins

    return aggregate_to_subbins(chroma_flux, n_subbins)


def compute_band_onset_strength(
    S: np.ndarray,
    sr: int,
    n_subbins: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute onset strength in 4 frequency bands.

    Bands: 0-200 Hz, 200-800 Hz, 800-4000 Hz, 4000-Nyquist
    """
    n_freq, n_frames = S.shape
    freq_bins = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)

    # Define band boundaries in frequency bins
    def freq_to_bin(freq_hz: float) -> int:
        return int(np.argmin(np.abs(freq_bins - freq_hz)))

    bin_low = freq_to_bin(BAND_FREQ_LOW)
    bin_low_mid = freq_to_bin(BAND_FREQ_LOW_MID)
    bin_high_mid = freq_to_bin(BAND_FREQ_HIGH_MID)

    # Split spectrogram into bands
    S_low = S[:bin_low, :]
    S_low_mid = S[bin_low:bin_low_mid, :]
    S_high_mid = S[bin_low_mid:bin_high_mid, :]
    S_high = S[bin_high_mid:, :]

    def band_onset_strength(S_band: np.ndarray) -> np.ndarray:
        """Compute onset strength for a frequency band."""
        if S_band.shape[0] == 0 or S_band.shape[1] < 2:
            return np.zeros(n_frames, dtype=np.float64)

        # Sum energy across frequency bins
        band_energy = np.sum(S_band, axis=0)

        # Onset = positive first-order difference
        onset = np.zeros(n_frames, dtype=np.float64)
        onset[1:] = np.maximum(0, np.diff(band_energy))

        return onset

    onset_low = aggregate_to_subbins(band_onset_strength(S_low), n_subbins)
    onset_low_mid = aggregate_to_subbins(band_onset_strength(S_low_mid), n_subbins)
    onset_high_mid = aggregate_to_subbins(band_onset_strength(S_high_mid), n_subbins)
    onset_high = aggregate_to_subbins(band_onset_strength(S_high), n_subbins)

    return onset_low, onset_low_mid, onset_high_mid, onset_high


def estimate_tempo_with_confidence(
    onset_strength: np.ndarray,
    sr: int,
) -> Tuple[float, float]:
    """
    Estimate tempo with confidence score.

    Returns:
        (tempo_bpm, confidence)
    """
    if len(onset_strength) < 8:
        return 0.0, 0.0

    # Use librosa's tempo estimation
    tempo_raw = librosa.beat.beat_track(onset_envelope=onset_strength, sr=sr, hop_length=HOP_LENGTH)[0]

    if isinstance(tempo_raw, np.ndarray):
        tempo = float(tempo_raw.item()) if tempo_raw.size > 0 else 0.0
    else:
        tempo = float(tempo_raw)

    # Clamp to reasonable range
    if tempo < MIN_TEMPO_BPM or tempo > MAX_TEMPO_BPM:
        return 0.0, 0.0

    # Compute confidence via autocorrelation strength
    max_lag = min(len(onset_strength) // 2, int(sr * 2 / HOP_LENGTH))
    if max_lag < 10:
        return tempo, 0.0

    ac = librosa.autocorrelate(onset_strength, max_size=max_lag)
    if ac[0] < 1e-10:
        return tempo, 0.0

    ac_norm = ac / ac[0]

    # Expected lag for detected tempo
    if tempo > 0:
        expected_lag = int((60.0 / tempo) * (sr / HOP_LENGTH))
        if 0 < expected_lag < len(ac_norm):
            confidence = float(ac_norm[expected_lag])
        else:
            confidence = 0.0
    else:
        confidence = 0.0

    return tempo, max(0.0, min(1.0, confidence))


def compute_syncopation(
    onset_strength: np.ndarray,
    tempo: float,
    sr: int,
) -> Tuple[float, float]:
    """
    Compute syncopation ratio with tempo-adaptive grid and phase search.

    Returns:
        (syncopation_ratio, best_phase)

    syncopation_ratio = off-grid energy / (on-grid energy + off-grid energy)
    Phase is normalized to [0, 1].
    """
    if tempo <= 0 or len(onset_strength) < 8:
        return 0.5, 0.0  # Neutral syncopation

    # Frames per beat and per grid position
    frames_per_beat = (60.0 / tempo) * (sr / HOP_LENGTH)
    frames_per_grid = frames_per_beat / SYNCOPATION_GRID_SUBDIVISION

    if frames_per_grid < 1:
        return 0.5, 0.0

    n_frames = len(onset_strength)

    best_on_grid_ratio = 0.0
    best_phase = 0.0

    # Phase search: try multiple offsets
    for phase_step in range(SYNCOPATION_PHASE_SEARCH_STEPS):
        phase_offset = (phase_step / SYNCOPATION_PHASE_SEARCH_STEPS) * frames_per_grid

        # Compute on-grid vs off-grid energy
        on_grid_energy = 0.0
        off_grid_energy = 0.0

        for i in range(n_frames):
            # Distance to nearest grid position
            grid_position = ((i - phase_offset) / frames_per_grid) % 1.0
            is_on_grid = grid_position < 0.25 or grid_position > 0.75

            if is_on_grid:
                on_grid_energy += onset_strength[i]
            else:
                off_grid_energy += onset_strength[i]

        total_energy = on_grid_energy + off_grid_energy
        if total_energy > 1e-10:
            on_grid_ratio = on_grid_energy / total_energy
            if on_grid_ratio > best_on_grid_ratio:
                best_on_grid_ratio = on_grid_ratio
                best_phase = phase_step / SYNCOPATION_PHASE_SEARCH_STEPS

    # Syncopation ratio is the OFF-grid proportion at best alignment
    syncopation_ratio = 1.0 - best_on_grid_ratio

    return syncopation_ratio, best_phase


def compute_swing(
    onset_strength: np.ndarray,
    tempo: float,
    sr: int,
) -> Tuple[float, float]:
    """
    Compute swing/shuffle as timing asymmetry within beats.

    Returns:
        (swing_median, swing_iqr)

    Swing ratio measures the imbalance between even and odd subdivisions.
    1.0 = straight (even), >1.0 = swing (first subdivision longer).
    """
    if tempo <= 0 or len(onset_strength) < 8:
        return 1.0, 0.0  # Straight feel by default

    frames_per_beat = (60.0 / tempo) * (sr / HOP_LENGTH)
    frames_per_subdivision = frames_per_beat / SWING_SUBDIVISION

    if frames_per_subdivision < 2:
        return 1.0, 0.0

    n_frames = len(onset_strength)

    # Collect swing ratios for each beat
    swing_ratios: List[float] = []

    beat_start = 0.0
    while beat_start + frames_per_beat <= n_frames:
        # First half of beat
        first_start = int(beat_start)
        first_end = int(beat_start + frames_per_subdivision)
        # Second half of beat
        second_start = first_end
        second_end = int(beat_start + frames_per_beat)

        if second_end <= n_frames:
            first_energy = np.sum(onset_strength[first_start:first_end])
            second_energy = np.sum(onset_strength[second_start:second_end])

            if second_energy > 1e-10:
                swing_ratios.append(first_energy / second_energy)
            elif first_energy > 1e-10:
                swing_ratios.append(2.0)  # Cap at 2x swing

        beat_start += frames_per_beat

    if len(swing_ratios) < 2:
        return 1.0, 0.0

    swing_ratios = np.array(swing_ratios)
    swing_median = float(np.median(swing_ratios))
    swing_iqr_val = float(iqr(swing_ratios))

    return swing_median, swing_iqr_val


def compute_coupling(
    trajectory_a: np.ndarray,
    trajectory_b: np.ndarray,
) -> float:
    """
    Compute coupling (Pearson correlation) between two trajectories.

    Returns:
        Correlation coefficient in [-1, 1], or 0.0 if degenerate.
    """
    if len(trajectory_a) != len(trajectory_b) or len(trajectory_a) < 2:
        return 0.0

    std_a = np.std(trajectory_a)
    std_b = np.std(trajectory_b)

    if std_a < 1e-10 or std_b < 1e-10:
        return 0.0

    correlation = np.corrcoef(trajectory_a, trajectory_b)[0, 1]

    if np.isnan(correlation):
        return 0.0

    return float(correlation)


def normalize_trajectory(trajectory: np.ndarray) -> np.ndarray:
    """
    Normalize trajectory to zero-mean, unit-variance.

    Returns zeros if degenerate.
    """
    std = np.std(trajectory)
    if std < 1e-10:
        return np.zeros_like(trajectory, dtype=np.float64)

    return (trajectory - np.mean(trajectory)) / std


def extract_dynamic_features(
    y: np.ndarray,
    sr: int,
    window_size_sec: float = 2.0,
) -> DynamicFeatures:
    """
    Extract all dynamic features for a segment/window.

    Args:
        y: Audio waveform (mono, normalized)
        sr: Sample rate
        window_size_sec: Window duration (2.0, 16.0, or 32.0)

    Returns:
        DynamicFeatures containing all extracted features
    """
    n_subbins = get_subbin_count(window_size_sec)

    # Handle degenerate case
    if len(y) < N_FFT:
        return DynamicFeatures(
            energy_trajectory=np.zeros(n_subbins, dtype=np.float64),
            brightness_trajectory=np.zeros(n_subbins, dtype=np.float64),
            onset_density_trajectory=np.zeros(n_subbins, dtype=np.float64),
            chroma_flux_trajectory=np.zeros(n_subbins, dtype=np.float64),
            band_onset_low=np.zeros(n_subbins, dtype=np.float64),
            band_onset_low_mid=np.zeros(n_subbins, dtype=np.float64),
            band_onset_high_mid=np.zeros(n_subbins, dtype=np.float64),
            band_onset_high=np.zeros(n_subbins, dtype=np.float64),
            syncopation_ratio=0.5,
            syncopation_phase=0.0,
            swing_median=1.0,
            swing_iqr=0.0,
            energy_brightness_coupling=0.0,
            onset_energy_coupling=0.0,
            estimated_tempo=0.0,
            tempo_confidence=0.0,
        )

    # Compute frame-level features
    rms, spectral_centroid, onset_strength, chroma, S = compute_frame_features(y, sr)

    # Aggregate to sub-bins
    energy_trajectory = aggregate_to_subbins(rms, n_subbins)
    brightness_trajectory = aggregate_to_subbins(spectral_centroid, n_subbins)
    onset_density_trajectory = aggregate_to_subbins(onset_strength, n_subbins)
    chroma_flux_trajectory = compute_chroma_flux(chroma, n_subbins)

    # Band-split onset strength
    band_onset_low, band_onset_low_mid, band_onset_high_mid, band_onset_high = (
        compute_band_onset_strength(S, sr, n_subbins)
    )

    # Tempo estimation
    estimated_tempo, tempo_confidence = estimate_tempo_with_confidence(onset_strength, sr)

    # Syncopation
    syncopation_ratio, syncopation_phase = compute_syncopation(
        onset_strength, estimated_tempo, sr
    )

    # Swing
    swing_median, swing_iqr_val = compute_swing(
        onset_strength, estimated_tempo, sr
    )

    # Coupling features
    energy_brightness_coupling = compute_coupling(energy_trajectory, brightness_trajectory)
    onset_energy_coupling = compute_coupling(onset_density_trajectory, energy_trajectory)

    # Normalize trajectories for storage
    energy_trajectory = normalize_trajectory(energy_trajectory)
    brightness_trajectory = normalize_trajectory(brightness_trajectory)
    onset_density_trajectory = normalize_trajectory(onset_density_trajectory)
    chroma_flux_trajectory = normalize_trajectory(chroma_flux_trajectory)
    band_onset_low = normalize_trajectory(band_onset_low)
    band_onset_low_mid = normalize_trajectory(band_onset_low_mid)
    band_onset_high_mid = normalize_trajectory(band_onset_high_mid)
    band_onset_high = normalize_trajectory(band_onset_high)

    return DynamicFeatures(
        energy_trajectory=energy_trajectory,
        brightness_trajectory=brightness_trajectory,
        onset_density_trajectory=onset_density_trajectory,
        chroma_flux_trajectory=chroma_flux_trajectory,
        band_onset_low=band_onset_low,
        band_onset_low_mid=band_onset_low_mid,
        band_onset_high_mid=band_onset_high_mid,
        band_onset_high=band_onset_high,
        syncopation_ratio=syncopation_ratio,
        syncopation_phase=syncopation_phase,
        swing_median=swing_median,
        swing_iqr=swing_iqr_val,
        energy_brightness_coupling=energy_brightness_coupling,
        onset_energy_coupling=onset_energy_coupling,
        estimated_tempo=estimated_tempo,
        tempo_confidence=tempo_confidence,
    )


def extract_dynamic_for_segment(
    y: np.ndarray,
    sr: int,
    start_sample: int,
    end_sample: int,
    window_size_sec: float = 2.0,
) -> DynamicFeatures:
    """
    Extract dynamic features for a specific segment of audio.

    Args:
        y: Full audio waveform
        sr: Sample rate
        start_sample: Segment start sample
        end_sample: Segment end sample
        window_size_sec: Window duration

    Returns:
        DynamicFeatures for the segment
    """
    segment_audio = y[start_sample:end_sample]
    return extract_dynamic_features(segment_audio, sr, window_size_sec)


def extract_dynamic_for_window(
    y: np.ndarray,
    sr: int,
    start_sec: float,
    window_size_sec: float,
) -> DynamicFeatures:
    """
    Extract dynamic features for a window specified in seconds.

    Used for on-demand 16s/32s window extraction during query.

    Args:
        y: Full audio waveform
        sr: Sample rate
        start_sec: Window start time
        window_size_sec: Window duration

    Returns:
        DynamicFeatures for the window
    """
    start_sample = int(start_sec * sr)
    end_sample = int((start_sec + window_size_sec) * sr)
    end_sample = min(end_sample, len(y))

    if end_sample <= start_sample:
        n_subbins = get_subbin_count(window_size_sec)
        return DynamicFeatures(
            energy_trajectory=np.zeros(n_subbins, dtype=np.float64),
            brightness_trajectory=np.zeros(n_subbins, dtype=np.float64),
            onset_density_trajectory=np.zeros(n_subbins, dtype=np.float64),
            chroma_flux_trajectory=np.zeros(n_subbins, dtype=np.float64),
            band_onset_low=np.zeros(n_subbins, dtype=np.float64),
            band_onset_low_mid=np.zeros(n_subbins, dtype=np.float64),
            band_onset_high_mid=np.zeros(n_subbins, dtype=np.float64),
            band_onset_high=np.zeros(n_subbins, dtype=np.float64),
            syncopation_ratio=0.5,
            syncopation_phase=0.0,
            swing_median=1.0,
            swing_iqr=0.0,
            energy_brightness_coupling=0.0,
            onset_energy_coupling=0.0,
            estimated_tempo=0.0,
            tempo_confidence=0.0,
        )

    window_audio = y[start_sample:end_sample]
    return extract_dynamic_features(window_audio, sr, window_size_sec)
