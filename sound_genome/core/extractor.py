"""
Feature extraction module.

Extracts objective measurable features organized into four categories:
- Pitch (chroma)
- Time/Rhythm (tempo, onsets, rhythm fingerprint)
- Loudness/Energy (RMS, dynamic range, energy envelope)
- Timbre (MFCCs, spectral descriptors)

INVARIANT: These extraction algorithms must not change without incrementing
the embedding version. Any change would invalidate all stored embeddings.
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

import numpy as np
import librosa

from .constants import (
    TARGET_SR,
    HOP_LENGTH,
    N_FFT,
    N_MFCC,
    N_CHROMA,
    RHYTHM_FP_LENGTH,
    ENERGY_ENVELOPE_LENGTH,
    BAND_SPLIT_LOW_MAX_HZ,
    BAND_SPLIT_MID_MAX_HZ,
    BAND_TIMBRE_DIM,
    VOCAL_FREQ_LOW_HZ,
    VOCAL_FREQ_HIGH_HZ,
)
from .segmenter import BaseSegmentInfo


@dataclass
class FrameLevelFeatures:
    """Frame-level features for an entire track or segment."""
    chroma: np.ndarray            # (12, n_frames)
    mfcc: np.ndarray              # (N_MFCC, n_frames)
    rms: np.ndarray               # (n_frames,)
    spectral_centroid: np.ndarray # (n_frames,)
    spectral_bandwidth: np.ndarray # (n_frames,)
    spectral_flatness: np.ndarray  # (n_frames,)
    onset_strength: np.ndarray     # (n_frames,)
    tempo: float                   # BPM estimate
    onset_times: np.ndarray        # onset event times in seconds
    n_frames: int
    sr: int
    hop_length: int


@dataclass
class SegmentFeatures:
    """Aggregated features for a segment."""
    # Pitch
    chroma_mean: np.ndarray       # (12,)
    chroma_std: np.ndarray        # (12,)

    # Time/Rhythm
    tempo: float
    onset_rate: float
    rhythm_fingerprint: np.ndarray  # (RHYTHM_FP_LENGTH,)

    # Loudness/Energy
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


def resample_vector(v: np.ndarray, target_length: int) -> np.ndarray:
    """Resample a 1-D vector to target_length via linear interpolation."""
    v = np.asarray(v, dtype=np.float64).ravel()
    if len(v) == 0:
        return np.zeros(target_length, dtype=np.float64)
    if len(v) == target_length:
        return v.copy()
    x_old = np.linspace(0.0, 1.0, len(v))
    x_new = np.linspace(0.0, 1.0, target_length)
    return np.interp(x_new, x_old, v)


def extract_frame_features(y: np.ndarray, sr: int) -> FrameLevelFeatures:
    """
    Extract frame-level features from audio waveform.

    Args:
        y: Audio waveform (mono, normalized)
        sr: Sample rate

    Returns:
        FrameLevelFeatures with all frame-level feature arrays
    """
    # Chroma
    chroma = librosa.feature.chroma_stft(
        y=y, sr=sr, hop_length=HOP_LENGTH, n_fft=N_FFT
    )

    # MFCCs
    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=N_MFCC, hop_length=HOP_LENGTH, n_fft=N_FFT
    )

    # RMS energy
    rms = librosa.feature.rms(
        y=y, hop_length=HOP_LENGTH, frame_length=N_FFT
    )[0]

    # Spectral features
    spectral_centroid = librosa.feature.spectral_centroid(
        y=y, sr=sr, hop_length=HOP_LENGTH, n_fft=N_FFT
    )[0]

    spectral_bandwidth = librosa.feature.spectral_bandwidth(
        y=y, sr=sr, hop_length=HOP_LENGTH, n_fft=N_FFT
    )[0]

    spectral_flatness = librosa.feature.spectral_flatness(
        y=y, hop_length=HOP_LENGTH, n_fft=N_FFT
    )[0]

    # Onset strength
    onset_strength = librosa.onset.onset_strength(
        y=y, sr=sr, hop_length=HOP_LENGTH
    )

    # Tempo estimation
    tempo_raw = librosa.beat.beat_track(y=y, sr=sr, hop_length=HOP_LENGTH)[0]
    if isinstance(tempo_raw, np.ndarray):
        tempo = float(tempo_raw.item()) if tempo_raw.size > 0 else 0.0
    else:
        tempo = float(tempo_raw)

    # Onset times
    onset_frames = librosa.onset.onset_detect(y=y, sr=sr, hop_length=HOP_LENGTH)
    onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=HOP_LENGTH)

    # Align all arrays to minimum frame count
    n_frames = min(
        chroma.shape[1], mfcc.shape[1], len(rms),
        len(spectral_centroid), len(spectral_bandwidth),
        len(spectral_flatness), len(onset_strength),
    )

    return FrameLevelFeatures(
        chroma=chroma[:, :n_frames],
        mfcc=mfcc[:, :n_frames],
        rms=rms[:n_frames],
        spectral_centroid=spectral_centroid[:n_frames],
        spectral_bandwidth=spectral_bandwidth[:n_frames],
        spectral_flatness=spectral_flatness[:n_frames],
        onset_strength=onset_strength[:n_frames],
        tempo=tempo,
        onset_times=onset_times,
        n_frames=n_frames,
        sr=sr,
        hop_length=HOP_LENGTH,
    )


def _estimate_segment_tempo(
    onset_strength: np.ndarray, sr: int, hop_length: int
) -> float:
    """
    Estimate tempo from onset-strength autocorrelation within a segment.

    Returns 0.0 if segment is too short or no plausible tempo found.
    """
    if len(onset_strength) < 8:
        return 0.0

    ac = librosa.autocorrelate(onset_strength, max_size=len(onset_strength) // 2)
    if len(ac) < 3:
        return 0.0

    # Skip lag-0
    ac = ac[1:]
    if len(ac) < 2:
        return 0.0

    frame_dur = hop_length / sr
    best_bpm = 0.0
    best_val = 0.0

    for i in range(1, len(ac) - 1):
        if ac[i] > ac[i - 1] and ac[i] > ac[i + 1] and ac[i] > 0:
            lag_sec = (i + 1) * frame_dur
            if lag_sec < 0.2:  # Skip periods < 0.2s (>300 BPM)
                continue
            bpm = 60.0 / lag_sec
            if 40.0 <= bpm <= 240.0 and ac[i] > best_val:
                best_bpm = bpm
                best_val = ac[i]

    return best_bpm


def _compute_rhythm_fingerprint(
    onset_strength: np.ndarray, sr: int, hop_length: int
) -> np.ndarray:
    """
    Compute fixed-length rhythm fingerprint via normalized autocorrelation.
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


def aggregate_segment_features(
    frame_features: FrameLevelFeatures,
    start_frame: int,
    end_frame: int,
    start_sec: float,
    end_sec: float,
    use_full_track_tempo: bool = False,
) -> SegmentFeatures:
    """
    Aggregate frame-level features over a segment range.

    Args:
        frame_features: Full track frame-level features
        start_frame: Start frame (inclusive)
        end_frame: End frame (exclusive)
        start_sec: Start time in seconds
        end_sec: End time in seconds
        use_full_track_tempo: If True, use track's tempo instead of segment estimate

    Returns:
        SegmentFeatures with aggregated statistics
    """
    ff = frame_features
    start_frame = max(0, start_frame)
    end_frame = min(ff.n_frames, end_frame)

    if end_frame <= start_frame:
        # Return zeros for empty/invalid segments
        return SegmentFeatures(
            chroma_mean=np.zeros(N_CHROMA),
            chroma_std=np.zeros(N_CHROMA),
            tempo=0.0,
            onset_rate=0.0,
            rhythm_fingerprint=np.zeros(RHYTHM_FP_LENGTH),
            rms_mean=0.0,
            rms_std=0.0,
            dynamic_range=0.0,
            energy_envelope=np.zeros(ENERGY_ENVELOPE_LENGTH),
            spectral_centroid_mean=0.0,
            spectral_centroid_std=0.0,
            spectral_bandwidth_mean=0.0,
            spectral_bandwidth_std=0.0,
            spectral_flatness_mean=0.0,
            spectral_flatness_std=0.0,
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

    seg_dur = max(end_sec - start_sec, 1e-10)

    # Pitch
    chroma_mean = np.mean(chroma_s, axis=1)
    chroma_std = np.std(chroma_s, axis=1)

    # MFCC
    mfcc_mean = np.mean(mfcc_s, axis=1)
    mfcc_std = np.std(mfcc_s, axis=1)

    # RMS / Energy
    rms_mean = float(np.mean(rms_s))
    rms_std = float(np.std(rms_s))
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
    if use_full_track_tempo:
        tempo = ff.tempo
    else:
        tempo = _estimate_segment_tempo(onset_s, ff.sr, ff.hop_length)

    # Onset rate
    onset_mask = (ff.onset_times >= start_sec) & (ff.onset_times < end_sec)
    onset_rate = float(np.sum(onset_mask)) / seg_dur

    # Rhythm fingerprint
    rhythm_fp = _compute_rhythm_fingerprint(onset_s, ff.sr, ff.hop_length)

    return SegmentFeatures(
        chroma_mean=chroma_mean,
        chroma_std=chroma_std,
        tempo=tempo,
        onset_rate=onset_rate,
        rhythm_fingerprint=rhythm_fp,
        rms_mean=rms_mean,
        rms_std=rms_std,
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


def time_to_frame(time_sec: float, sr: int, hop_length: int) -> int:
    """Convert time in seconds to frame index."""
    return int(time_sec * sr / hop_length)


def extract_base_segment_features(
    y: np.ndarray,
    sr: int,
    segments: List[BaseSegmentInfo],
) -> Tuple[FrameLevelFeatures, List[SegmentFeatures]]:
    """
    Extract features for all base segments in a track.

    Args:
        y: Audio waveform
        sr: Sample rate
        segments: List of base segment info

    Returns:
        (frame_features, list of SegmentFeatures)
    """
    # Extract frame-level features for entire track
    frame_features = extract_frame_features(y, sr)

    # Aggregate for each segment
    segment_features_list = []
    for seg in segments:
        start_frame = time_to_frame(seg.start_sec, sr, HOP_LENGTH)
        end_frame = time_to_frame(seg.end_sec, sr, HOP_LENGTH)

        seg_features = aggregate_segment_features(
            frame_features,
            start_frame,
            end_frame,
            seg.start_sec,
            seg.end_sec,
            use_full_track_tempo=False,
        )
        segment_features_list.append(seg_features)

    return frame_features, segment_features_list


# =============================================================================
# STATIC v2: KEY-AWARE HARMONY, VOCAL, BAND-SPLIT TIMBRE
# =============================================================================

# Krumhansl-Schmuckler key profiles
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
                           2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
                           2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def estimate_key(chroma_profile: np.ndarray) -> Tuple[int, float]:
    """
    Estimate musical key using Krumhansl-Schmuckler algorithm.

    Args:
        chroma_profile: (12,) mean chroma vector

    Returns:
        (key_index, confidence)
        key_index: 0-11 = C major through B major, 12-23 = C minor through B minor
        confidence: correlation coefficient of best match [0, 1]
    """
    chroma_profile = np.asarray(chroma_profile, dtype=np.float64)
    if np.sum(chroma_profile) < 1e-10:
        return 0, 0.0

    best_key = 0
    best_corr = -1.0

    for shift in range(12):
        rotated = np.roll(chroma_profile, -shift)
        # Major
        corr_maj = float(np.corrcoef(rotated, MAJOR_PROFILE)[0, 1])
        if np.isnan(corr_maj):
            corr_maj = 0.0
        if corr_maj > best_corr:
            best_corr = corr_maj
            best_key = shift  # 0-11 = major keys
        # Minor
        corr_min = float(np.corrcoef(rotated, MINOR_PROFILE)[0, 1])
        if np.isnan(corr_min):
            corr_min = 0.0
        if corr_min > best_corr:
            best_corr = corr_min
            best_key = shift + 12  # 12-23 = minor keys

    confidence = max(0.0, best_corr)
    return best_key, confidence


def compute_key_relative_chroma(chroma_mean: np.ndarray, key_index: int) -> np.ndarray:
    """
    Rotate chroma so tonic is at index 0.

    Args:
        chroma_mean: (12,) absolute chroma
        key_index: 0-23 from estimate_key

    Returns:
        (12,) key-relative chroma
    """
    tonic = key_index % 12
    return np.roll(chroma_mean, -tonic)


def extract_tonnetz(y: np.ndarray, sr: int) -> np.ndarray:
    """
    Extract tonal centroid (tonnetz) features averaged over the segment.

    Args:
        y: Audio waveform
        sr: Sample rate

    Returns:
        (6,) mean tonnetz vector
    """
    tonnetz = librosa.feature.tonnetz(y=y, sr=sr)  # (6, n_frames)
    return np.mean(tonnetz, axis=1)  # (6,)


def extract_chroma_flux(chroma: np.ndarray) -> Tuple[float, float]:
    """
    Compute chroma flux (frame-to-frame chroma change) statistics.

    Args:
        chroma: (12, n_frames) chroma matrix

    Returns:
        (flux_mean, flux_std)
    """
    if chroma.shape[1] < 2:
        return 0.0, 0.0
    diff = np.sum(np.abs(np.diff(chroma, axis=1)), axis=0)  # (n_frames-1,)
    return float(np.mean(diff)), float(np.std(diff))


def extract_vocal_features(
    y: np.ndarray, sr: int
) -> Tuple[float, np.ndarray]:
    """
    Extract vocal presence proxy and vocal timbre embedding.

    Vocal presence: ratio of energy in 1-4kHz band vs full spectrum,
    weighted by spectral flatness (flat = noise, not vocal).

    Vocal timbre: MFCCs computed from the 1-4kHz bandpass-filtered signal.

    Args:
        y: Audio waveform
        sr: Sample rate

    Returns:
        (vocal_presence: float [0,1], vocal_timbre_embedding: ndarray (13,))
    """
    from scipy.signal import butter, sosfilt

    # Full-band energy
    full_energy = float(np.sum(y ** 2))
    if full_energy < 1e-12:
        return 0.0, np.zeros(N_MFCC, dtype=np.float64)

    # Vocal band energy (1-4kHz)
    nyquist = sr / 2.0
    low_cut = min(VOCAL_FREQ_LOW_HZ / nyquist, 0.99)
    high_cut = min(VOCAL_FREQ_HIGH_HZ / nyquist, 0.99)
    if low_cut >= high_cut:
        return 0.0, np.zeros(N_MFCC, dtype=np.float64)

    sos = butter(4, [low_cut, high_cut], btype='band', output='sos')
    y_vocal = sosfilt(sos, y)
    vocal_energy = float(np.sum(y_vocal ** 2))

    # Band energy ratio
    band_ratio = vocal_energy / full_energy

    # Spectral flatness (high flatness = noise-like, low = tonal/vocal)
    sf = librosa.feature.spectral_flatness(y=y, hop_length=HOP_LENGTH, n_fft=N_FFT)
    mean_flatness = float(np.mean(sf))

    # vocal_presence: high band ratio + low flatness = likely vocal
    vocal_presence = float(np.clip(band_ratio * (1.0 - mean_flatness) * 3.0, 0.0, 1.0))

    # Vocal timbre: MFCC from bandpass-filtered signal
    if np.sum(y_vocal ** 2) < 1e-12:
        vocal_timbre = np.zeros(N_MFCC, dtype=np.float64)
    else:
        mfcc_vocal = librosa.feature.mfcc(
            y=y_vocal, sr=sr, n_mfcc=N_MFCC,
            hop_length=HOP_LENGTH, n_fft=N_FFT
        )
        vocal_timbre = np.mean(mfcc_vocal, axis=1)  # (13,)

    return vocal_presence, vocal_timbre


def extract_band_split_timbre(
    y: np.ndarray, sr: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Extract band-split timbre descriptors and harmonic ratio.

    Each band gets an 8-dimensional summary:
      [spectral_centroid_mean, spectral_centroid_std,
       spectral_bandwidth_mean, spectral_bandwidth_std,
       mfcc_0_mean, mfcc_1_mean, mfcc_2_mean, rms_mean]

    Harmonic ratio: energy(harmonic) / energy(harmonic + percussive)
    via librosa.decompose.hpss.

    Args:
        y: Audio waveform
        sr: Sample rate

    Returns:
        (band_low: (8,), band_mid: (8,), band_high: (8,), harmonic_ratio: float)
    """
    from scipy.signal import butter, sosfilt

    nyquist = sr / 2.0

    def _band_summary(y_band: np.ndarray) -> np.ndarray:
        """Compute 8-dim summary for a frequency band."""
        if len(y_band) < N_FFT or np.sum(y_band ** 2) < 1e-12:
            return np.zeros(BAND_TIMBRE_DIM, dtype=np.float64)

        sc = librosa.feature.spectral_centroid(
            y=y_band, sr=sr, hop_length=HOP_LENGTH, n_fft=N_FFT
        )[0]
        sb = librosa.feature.spectral_bandwidth(
            y=y_band, sr=sr, hop_length=HOP_LENGTH, n_fft=N_FFT
        )[0]
        mfcc = librosa.feature.mfcc(
            y=y_band, sr=sr, n_mfcc=3, hop_length=HOP_LENGTH, n_fft=N_FFT
        )
        rms = librosa.feature.rms(
            y=y_band, hop_length=HOP_LENGTH, frame_length=N_FFT
        )[0]

        return np.array([
            float(np.mean(sc)), float(np.std(sc)),
            float(np.mean(sb)), float(np.std(sb)),
            float(np.mean(mfcc[0])), float(np.mean(mfcc[1])),
            float(np.mean(mfcc[2])),
            float(np.mean(rms)),
        ], dtype=np.float64)

    def _lowpass(cutoff_hz):
        cutoff = min(cutoff_hz / nyquist, 0.999)
        sos = butter(4, cutoff, btype='low', output='sos')
        return sosfilt(sos, y)

    def _bandpass(low_hz, high_hz):
        low = max(low_hz / nyquist, 0.001)
        high = min(high_hz / nyquist, 0.999)
        if low >= high:
            return np.zeros_like(y)
        sos = butter(4, [low, high], btype='band', output='sos')
        return sosfilt(sos, y)

    def _highpass(cutoff_hz):
        cutoff = max(cutoff_hz / nyquist, 0.001)
        sos = butter(4, cutoff, btype='high', output='sos')
        return sosfilt(sos, y)

    y_low = _lowpass(BAND_SPLIT_LOW_MAX_HZ)
    y_mid = _bandpass(BAND_SPLIT_LOW_MAX_HZ, BAND_SPLIT_MID_MAX_HZ)
    y_high = _highpass(BAND_SPLIT_MID_MAX_HZ)

    band_low = _band_summary(y_low)
    band_mid = _band_summary(y_mid)
    band_high = _band_summary(y_high)

    # Harmonic ratio via HPSS
    if len(y) < N_FFT:
        harmonic_ratio = 0.5
    else:
        S = librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH)
        S_harm, S_perc = librosa.decompose.hpss(S)
        harm_energy = float(np.sum(np.abs(S_harm) ** 2))
        perc_energy = float(np.sum(np.abs(S_perc) ** 2))
        total = harm_energy + perc_energy
        harmonic_ratio = harm_energy / total if total > 1e-12 else 0.5

    return band_low, band_mid, band_high, harmonic_ratio


def extract_harmony_at_scale(
    y: np.ndarray, sr: int, window_size_sec: float
) -> Tuple[int, float, np.ndarray, np.ndarray, float, float]:
    """
    Extract harmony features for a window of audio.

    Used at ingest time for 2s, 8s, 16s, 32s windows.

    Args:
        y: Audio waveform for this window
        sr: Sample rate
        window_size_sec: Size of this window

    Returns:
        (key_index, key_confidence, chroma_key_relative, tonnetz_mean,
         chroma_flux_mean, chroma_flux_std)
    """
    if len(y) < N_FFT:
        return 0, 0.0, np.zeros(12), np.zeros(6), 0.0, 0.0

    # Chroma
    chroma = librosa.feature.chroma_stft(
        y=y, sr=sr, hop_length=HOP_LENGTH, n_fft=N_FFT
    )
    chroma_mean = np.mean(chroma, axis=1)  # (12,)

    # Key estimation
    key_index, key_confidence = estimate_key(chroma_mean)

    # Key-relative chroma
    chroma_key_relative = compute_key_relative_chroma(chroma_mean, key_index)

    # Tonnetz
    tonnetz_mean = extract_tonnetz(y, sr)

    # Chroma flux
    flux_mean, flux_std = extract_chroma_flux(chroma)

    return key_index, key_confidence, chroma_key_relative, tonnetz_mean, flux_mean, flux_std


def aggregate_v2_segment_features(
    y_segment: np.ndarray,
    sr: int,
    frame_features: FrameLevelFeatures,
    start_frame: int,
    end_frame: int,
    start_sec: float,
    end_sec: float,
) -> Tuple[SegmentFeatures, dict]:
    """
    Extract both v1 and v2 features for a 2s segment.

    Returns:
        (v1_features: SegmentFeatures, v2_extras: dict)
        v2_extras contains: key_index, key_confidence, chroma_key_relative,
        chroma_flux_mean, chroma_flux_std, tonnetz_mean, vocal_presence,
        vocal_timbre_embedding, band_timbre_low, band_timbre_mid,
        band_timbre_high, harmonic_ratio
    """
    # Get v1 features (unchanged)
    v1 = aggregate_segment_features(
        frame_features, start_frame, end_frame, start_sec, end_sec
    )

    # v2 harmony features for 2s scale
    key_index, key_confidence, chroma_kr, tonnetz, flux_mean, flux_std = (
        extract_harmony_at_scale(y_segment, sr, end_sec - start_sec)
    )

    # Vocal features
    vocal_presence, vocal_timbre = extract_vocal_features(y_segment, sr)

    # Band-split timbre
    band_low, band_mid, band_high, harm_ratio = extract_band_split_timbre(
        y_segment, sr
    )

    v2_extras = {
        'key_index': key_index,
        'key_confidence': key_confidence,
        'chroma_key_relative': chroma_kr,
        'chroma_flux_mean': flux_mean,
        'chroma_flux_std': flux_std,
        'tonnetz_mean': tonnetz,
        'vocal_presence': vocal_presence,
        'vocal_timbre_embedding': vocal_timbre,
        'band_timbre_low': band_low,
        'band_timbre_mid': band_mid,
        'band_timbre_high': band_high,
        'harmonic_ratio': harm_ratio,
    }

    return v1, v2_extras
