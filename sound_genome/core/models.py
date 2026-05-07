"""
Data models for Sound Genome.

These define the contracts between modules. The schema is designed to
map directly to relational storage (SQLite/Postgres) or document stores.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Set, Tuple
from datetime import datetime
import uuid
import numpy as np


def generate_id() -> str:
    """Generate a unique identifier."""
    return str(uuid.uuid4())


@dataclass
class Track:
    """A complete audio track in the library."""
    track_id: str
    file_path: str
    file_hash: str  # SHA256 of file contents
    duration_sec: float
    sample_rate: int
    n_segments: int
    fingerprint_version: str
    embedding_version: str           # Static embedding version
    dynamic_embedding_version: str   # Dynamic embedding version
    vibe_descriptor_version: str     # Track-level vibe descriptor version
    ingested_at: datetime = field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = field(default_factory=dict)  # Optional user metadata

    @classmethod
    def create(cls, file_path: str, file_hash: str, duration_sec: float,
               sample_rate: int, n_segments: int, fingerprint_version: str,
               embedding_version: str, dynamic_embedding_version: str,
               vibe_descriptor_version: str) -> "Track":
        return cls(
            track_id=generate_id(),
            file_path=file_path,
            file_hash=file_hash,
            duration_sec=duration_sec,
            sample_rate=sample_rate,
            n_segments=n_segments,
            fingerprint_version=fingerprint_version,
            embedding_version=embedding_version,
            dynamic_embedding_version=dynamic_embedding_version,
            vibe_descriptor_version=vibe_descriptor_version,
        )


@dataclass
class Segment:
    """
    A base segment (atomic unit) of audio.

    Base segments are always BASE_SEGMENT_SEC (2.0s) with BASE_HOP_SEC (1.0s) hop.
    Larger windows are computed dynamically by aggregating adjacent segments.
    """
    segment_id: str
    track_id: str
    segment_index: int  # 0-indexed position in track
    start_sec: float
    end_sec: float
    duration_sec: float
    is_silent: bool
    rms_mean: float
    fingerprint_version: str
    embedding_version: str

    @classmethod
    def create(cls, track_id: str, segment_index: int, start_sec: float,
               end_sec: float, is_silent: bool, rms_mean: float,
               fingerprint_version: str, embedding_version: str) -> "Segment":
        return cls(
            segment_id=generate_id(),
            track_id=track_id,
            segment_index=segment_index,
            start_sec=start_sec,
            end_sec=end_sec,
            duration_sec=end_sec - start_sec,
            is_silent=is_silent,
            rms_mean=rms_mean,
            fingerprint_version=fingerprint_version,
            embedding_version=embedding_version,
        )


@dataclass
class ConstellationFingerprint:
    """
    Constellation hash fingerprint for a segment.

    Contains a list of (time_offset_ms, hash_value) tuples where:
    - time_offset_ms: milliseconds from segment start
    - hash_value: 32-bit hash encoding (f1, f2, delta_t)
    """
    fingerprint_id: str
    segment_id: str
    track_id: str  # Denormalized for efficient lookup
    hashes: List[Tuple[int, int]]  # (time_offset_ms, hash_value)
    version: str

    @classmethod
    def create(cls, segment_id: str, track_id: str,
               hashes: List[Tuple[int, int]], version: str) -> "ConstellationFingerprint":
        return cls(
            fingerprint_id=generate_id(),
            segment_id=segment_id,
            track_id=track_id,
            hashes=hashes,
            version=version,
        )


@dataclass
class SegmentEmbedding:
    """
    Rich feature embedding for a segment.

    Contains all extracted features organized by category.
    Stored either as NPY file (path) or compressed blob.
    """
    embedding_id: str
    segment_id: str
    track_id: str  # Denormalized
    version: str

    # Pitch features
    chroma_mean: np.ndarray  # (12,)
    chroma_std: np.ndarray   # (12,)

    # Time/Rhythm features
    tempo: float
    onset_rate: float
    rhythm_fingerprint: np.ndarray  # (RHYTHM_FP_LENGTH,)

    # Loudness/Energy features
    rms_mean: float
    rms_std: float
    dynamic_range: float
    energy_envelope: np.ndarray  # (ENERGY_ENVELOPE_LENGTH,)

    # Timbre features
    spectral_centroid_mean: float
    spectral_centroid_std: float
    spectral_bandwidth_mean: float
    spectral_bandwidth_std: float
    spectral_flatness_mean: float
    spectral_flatness_std: float
    mfcc_mean: np.ndarray  # (N_MFCC,)
    mfcc_std: np.ndarray   # (N_MFCC,)

    # === v2 features (Optional for backward compat with emb_v1 data) ===

    # Key-aware harmony
    key_index: Optional[int] = None           # 0-23 (12 major + 12 minor)
    key_confidence: Optional[float] = None    # [0, 1]
    chroma_key_relative: Optional[np.ndarray] = None  # (12,) rotated chroma
    chroma_flux_mean: Optional[float] = None
    chroma_flux_std: Optional[float] = None
    tonnetz_mean: Optional[np.ndarray] = None  # (6,)

    # Vocal features
    vocal_presence: Optional[float] = None    # [0, 1]
    vocal_timbre_embedding: Optional[np.ndarray] = None  # (13,)

    # Band-split timbre
    band_timbre_low: Optional[np.ndarray] = None   # (8,)
    band_timbre_mid: Optional[np.ndarray] = None   # (8,)
    band_timbre_high: Optional[np.ndarray] = None  # (8,)
    harmonic_ratio: Optional[float] = None          # [0, 1]

    # Storage reference
    data_path: Optional[str] = None  # Path to NPY file

    @classmethod
    def create(cls, segment_id: str, track_id: str, version: str,
               chroma_mean: np.ndarray, chroma_std: np.ndarray,
               tempo: float, onset_rate: float, rhythm_fingerprint: np.ndarray,
               rms_mean: float, rms_std: float, dynamic_range: float,
               energy_envelope: np.ndarray,
               spectral_centroid_mean: float, spectral_centroid_std: float,
               spectral_bandwidth_mean: float, spectral_bandwidth_std: float,
               spectral_flatness_mean: float, spectral_flatness_std: float,
               mfcc_mean: np.ndarray, mfcc_std: np.ndarray,
               data_path: Optional[str] = None,
               key_index: Optional[int] = None,
               key_confidence: Optional[float] = None,
               chroma_key_relative: Optional[np.ndarray] = None,
               chroma_flux_mean: Optional[float] = None,
               chroma_flux_std: Optional[float] = None,
               tonnetz_mean: Optional[np.ndarray] = None,
               vocal_presence: Optional[float] = None,
               vocal_timbre_embedding: Optional[np.ndarray] = None,
               band_timbre_low: Optional[np.ndarray] = None,
               band_timbre_mid: Optional[np.ndarray] = None,
               band_timbre_high: Optional[np.ndarray] = None,
               harmonic_ratio: Optional[float] = None,
               ) -> "SegmentEmbedding":
        return cls(
            embedding_id=generate_id(),
            segment_id=segment_id,
            track_id=track_id,
            version=version,
            chroma_mean=chroma_mean,
            chroma_std=chroma_std,
            tempo=tempo,
            onset_rate=onset_rate,
            rhythm_fingerprint=rhythm_fingerprint,
            rms_mean=rms_mean,
            rms_std=rms_std,
            dynamic_range=dynamic_range,
            energy_envelope=energy_envelope,
            spectral_centroid_mean=spectral_centroid_mean,
            spectral_centroid_std=spectral_centroid_std,
            spectral_bandwidth_mean=spectral_bandwidth_mean,
            spectral_bandwidth_std=spectral_bandwidth_std,
            spectral_flatness_mean=spectral_flatness_mean,
            spectral_flatness_std=spectral_flatness_std,
            mfcc_mean=mfcc_mean,
            mfcc_std=mfcc_std,
            key_index=key_index,
            key_confidence=key_confidence,
            chroma_key_relative=chroma_key_relative,
            chroma_flux_mean=chroma_flux_mean,
            chroma_flux_std=chroma_flux_std,
            tonnetz_mean=tonnetz_mean,
            vocal_presence=vocal_presence,
            vocal_timbre_embedding=vocal_timbre_embedding,
            band_timbre_low=band_timbre_low,
            band_timbre_mid=band_timbre_mid,
            band_timbre_high=band_timbre_high,
            harmonic_ratio=harmonic_ratio,
            data_path=data_path,
        )


@dataclass
class HarmonyEmbedding:
    """
    Multi-scale harmony embedding extracted at ingest time.

    Stores key-aware harmonic features at 2s, 8s, 16s, and 32s scales.
    The 2s scale duplicates what's in SegmentEmbedding for convenience;
    the longer scales are ONLY stored here.
    """
    harmony_id: str
    segment_id: str       # References the base 2s segment at the START of this window
    track_id: str
    version: str
    window_size_sec: float  # 2.0, 8.0, 16.0, or 32.0

    # Key estimation for this window
    key_index: int          # 0-23
    key_confidence: float   # [0, 1]

    # Key-relative chroma (tonic = index 0)
    chroma_key_relative: np.ndarray  # (12,)

    # Tonal centroid
    tonnetz_mean: np.ndarray  # (6,)

    # Chroma flux stats
    chroma_flux_mean: float
    chroma_flux_std: float

    @classmethod
    def create(cls, segment_id: str, track_id: str, version: str,
               window_size_sec: float, key_index: int, key_confidence: float,
               chroma_key_relative: np.ndarray, tonnetz_mean: np.ndarray,
               chroma_flux_mean: float, chroma_flux_std: float) -> "HarmonyEmbedding":
        return cls(
            harmony_id=generate_id(),
            segment_id=segment_id,
            track_id=track_id,
            version=version,
            window_size_sec=window_size_sec,
            key_index=key_index,
            key_confidence=key_confidence,
            chroma_key_relative=chroma_key_relative,
            tonnetz_mean=tonnetz_mean,
            chroma_flux_mean=chroma_flux_mean,
            chroma_flux_std=chroma_flux_std,
        )


# =============================================================================
# DYNAMIC EMBEDDINGS
# =============================================================================

@dataclass
class DynamicEmbedding:
    """
    Dynamic (time-evolving) embedding for a segment.

    Captures trajectories, groove descriptors, and coupling features
    that represent how audio properties change over time within the segment.
    Stored separately from static embeddings with independent versioning.
    """
    dynamic_id: str
    segment_id: str
    track_id: str
    version: str
    window_size_sec: float  # 2.0, 16.0, or 32.0

    # Energy arc (trajectory over sub-bins)
    energy_trajectory: np.ndarray  # (n_subbins,)

    # Brightness arc (spectral centroid trajectory)
    brightness_trajectory: np.ndarray  # (n_subbins,)

    # Onset density arc
    onset_density_trajectory: np.ndarray  # (n_subbins,)

    # Pitch motion (chroma change rate over time)
    chroma_flux_trajectory: np.ndarray  # (n_subbins,)

    # Band-split onset strength trajectories (4 bands)
    band_onset_low: np.ndarray          # (n_subbins,) 0-200 Hz
    band_onset_low_mid: np.ndarray      # (n_subbins,) 200-800 Hz
    band_onset_high_mid: np.ndarray     # (n_subbins,) 800-4000 Hz
    band_onset_high: np.ndarray         # (n_subbins,) 4000-Nyquist

    # Groove descriptors
    syncopation_ratio: float            # On-grid vs off-grid energy ratio
    syncopation_phase: float            # Best phase alignment (0-1)
    swing_median: float                 # Median swing ratio
    swing_iqr: float                    # Swing interquartile range

    # Coupling features
    energy_brightness_coupling: float   # Correlation of energy and brightness
    onset_energy_coupling: float        # Correlation of onset density and energy

    # Derived tempo for this window (may differ from static)
    estimated_tempo: float
    tempo_confidence: float

    @classmethod
    def create(
        cls,
        segment_id: str,
        track_id: str,
        version: str,
        window_size_sec: float,
        energy_trajectory: np.ndarray,
        brightness_trajectory: np.ndarray,
        onset_density_trajectory: np.ndarray,
        chroma_flux_trajectory: np.ndarray,
        band_onset_low: np.ndarray,
        band_onset_low_mid: np.ndarray,
        band_onset_high_mid: np.ndarray,
        band_onset_high: np.ndarray,
        syncopation_ratio: float,
        syncopation_phase: float,
        swing_median: float,
        swing_iqr: float,
        energy_brightness_coupling: float,
        onset_energy_coupling: float,
        estimated_tempo: float,
        tempo_confidence: float,
    ) -> "DynamicEmbedding":
        return cls(
            dynamic_id=generate_id(),
            segment_id=segment_id,
            track_id=track_id,
            version=version,
            window_size_sec=window_size_sec,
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
            swing_iqr=swing_iqr,
            energy_brightness_coupling=energy_brightness_coupling,
            onset_energy_coupling=onset_energy_coupling,
            estimated_tempo=estimated_tempo,
            tempo_confidence=tempo_confidence,
        )


@dataclass
class TrackVibeDescriptor:
    """
    Fixed-length (128-dim) descriptor for track-level vibe/behavior similarity.

    Used in Level 1 vibe retrieval lane. Derived deterministically from
    the track's dynamic embeddings at ingest time.
    """
    descriptor_id: str
    track_id: str
    version: str

    # The 128-dimensional descriptor vector
    descriptor: np.ndarray  # (128,)

    # Component breakdown for interpretability
    # (these sum/concatenate to form the full descriptor)
    energy_arc_summary: np.ndarray      # (16,)
    brightness_arc_summary: np.ndarray  # (16,)
    onset_arc_summary: np.ndarray       # (16,)
    pitch_motion_summary: np.ndarray    # (16,)
    groove_summary: np.ndarray          # (32,) includes band-split + syncopation + swing
    coupling_summary: np.ndarray        # (16,)
    tempo_summary: np.ndarray           # (16,) tempo histogram / distribution

    @classmethod
    def create(
        cls,
        track_id: str,
        version: str,
        descriptor: np.ndarray,
        energy_arc_summary: np.ndarray,
        brightness_arc_summary: np.ndarray,
        onset_arc_summary: np.ndarray,
        pitch_motion_summary: np.ndarray,
        groove_summary: np.ndarray,
        coupling_summary: np.ndarray,
        tempo_summary: np.ndarray,
    ) -> "TrackVibeDescriptor":
        return cls(
            descriptor_id=generate_id(),
            track_id=track_id,
            version=version,
            descriptor=descriptor,
            energy_arc_summary=energy_arc_summary,
            brightness_arc_summary=brightness_arc_summary,
            onset_arc_summary=onset_arc_summary,
            pitch_motion_summary=pitch_motion_summary,
            groove_summary=groove_summary,
            coupling_summary=coupling_summary,
            tempo_summary=tempo_summary,
        )


# =============================================================================
# TRACK-LEVEL STATIC SUMMARY (for fallback similarity)
# =============================================================================

@dataclass
class TrackStaticSummaryV2:
    """
    Track-level summary of v2 static features, aggregated from non-silent
    segment embeddings. Used for fallback similarity when aligned/structural
    matches are unavailable.

    All array fields are means over non-silent segments.
    """
    track_id: str

    # Harmony
    mean_chroma_key_relative: Optional[np.ndarray] = None  # (12,)
    mean_tonnetz: Optional[np.ndarray] = None               # (6,)
    mean_chroma_flux: Optional[float] = None
    estimated_key: Optional[int] = None                     # 0-23
    key_confidence: Optional[float] = None

    # Vocal
    mean_vocal_presence: Optional[float] = None
    mean_vocal_timbre: Optional[np.ndarray] = None          # (13,)

    # Instrument
    mean_band_timbre_low: Optional[np.ndarray] = None      # (8,)
    mean_band_timbre_mid: Optional[np.ndarray] = None      # (8,)
    mean_band_timbre_high: Optional[np.ndarray] = None     # (8,)
    mean_harmonic_ratio: Optional[float] = None

    # Literal (union of all segment hashes)
    hash_set: Set[int] = field(default_factory=set)

    # Metadata
    n_segments_used: int = 0


# =============================================================================
# THREE-VIEW SIMILARITY STRUCTURES
# =============================================================================

@dataclass
class ThreeViewSimilarity:
    """
    Container for static, dynamic, and combined similarity values.
    Used at both segment-level and track-level.
    """
    static_similarity: float
    dynamic_similarity: float
    combined_similarity: float  # Geometric blend: (static^α) * (dynamic^(1-α))

    # Optional per-category breakdowns
    static_breakdown: Optional[Dict[str, float]] = None   # pitch, time, loudness, timbre
    dynamic_breakdown: Optional[Dict[str, float]] = None  # energy_arc, brightness_arc, etc.


@dataclass
class SegmentMatch:
    """
    A match between two segments from different tracks.

    Supports both legacy format and new three-view similarity.
    """
    query_segment_id: str
    query_start_sec: float
    query_end_sec: float
    candidate_segment_id: str
    candidate_track_id: str
    candidate_start_sec: float
    candidate_end_sec: float
    offset_sec: float  # candidate_mid - query_mid
    window_size_sec: float

    # Legacy similarity dict (backwards compat: overall, pitch, time, loudness, timbre)
    similarity: Dict[str, float] = field(default_factory=dict)

    # Three-view similarity (new)
    static_similarity: Optional[float] = None   # Overall static similarity
    dynamic_similarity: Optional[float] = None  # Overall dynamic similarity
    combined_similarity: Optional[float] = None # Geometric blend

    # Optional breakdowns
    dynamic_breakdown: Optional[Dict[str, float]] = None  # energy_arc, brightness_arc, etc.

    # Match source (for two-pass MNN)
    match_type: str = "structural"  # "structural" (static MNN) or "vibe" (dynamic MNN)


@dataclass
class MergedMatch:
    """
    A merged match spanning multiple segments (after offset-lane clustering).

    Supports both legacy format and new three-view similarity.
    """
    query_start_sec: float
    query_end_sec: float
    candidate_track_id: str
    candidate_start_sec: float
    candidate_end_sec: float
    duration_sec: float
    offset_sec: float
    lane_id: int

    # Legacy similarity dict (backwards compat)
    similarity: Dict[str, float] = field(default_factory=dict)

    constituent_matches: int = 0
    window_sizes_used: List[float] = field(default_factory=list)

    # Three-view similarity (new, aggregated from constituent matches)
    static_similarity: Optional[float] = None
    dynamic_similarity: Optional[float] = None
    combined_similarity: Optional[float] = None

    # Match type (for two-pass MNN)
    match_type: str = "structural"  # "structural" or "vibe"
    rank: int = 0


@dataclass
class TrackSimilarityResult:
    """
    Complete similarity result for a candidate track.

    Supports both legacy format and new three-view output.
    """
    candidate_track_id: str
    candidate_file_path: str

    # Three-view song-level scores (new)
    overall_static_similarity: float = 0.0
    overall_dynamic_similarity: Optional[float] = None
    overall_combined_similarity: float = 0.0

    # Legacy overall (backwards compat, same as overall_static_similarity)
    overall_similarity: float = 0.0

    # Static per-category breakdown (legacy names for backwards compat)
    pitch_similarity: float = 0.0
    time_similarity: float = 0.0
    loudness_similarity: float = 0.0
    timbre_similarity: float = 0.0

    # Static v2 per-category breakdown (aligned, from structural matches)
    harmony_similarity: float = 0.0
    vocal_similarity: float = 0.0
    instrument_similarity: float = 0.0
    literal_similarity: float = 0.0

    # Static fallback (track-level materials similarity, no alignment needed)
    static_fallback_similarity: Optional[float] = None
    static_fallback_breakdown: Optional[Dict[str, float]] = None  # harmony, vocal, instrument, literal

    # Aggregated metrics
    total_matched_duration_sec: float = 0.0
    query_coverage: float = 0.0
    candidate_coverage: float = 0.0
    dominant_lane_offset_sec: float = 0.0
    n_matches: int = 0

    # Evidence: all merged matches (backwards compat)
    merged_matches: List[MergedMatch] = field(default_factory=list)

    # Evidence: two separate match sets (new, for two-pass MNN)
    structural_matches: List[MergedMatch] = field(default_factory=list)
    vibe_matches: List[MergedMatch] = field(default_factory=list)

    # Retrieval source info
    retrieval_lanes: List[str] = field(default_factory=list)

    # Debug info
    debug: Dict[str, Any] = field(default_factory=dict)


@dataclass
class QueryResult:
    """
    Complete result of a similarity query.

    Updated for multi-lane retrieval and three-view output.
    """
    query_track_path: str
    query_duration_sec: float = 0.0
    query_n_segments: int = 0

    # Ranking mode used
    ranking_mode: str = "combined"  # "static", "dynamic", or "combined"
    static_weight_alpha: float = 0.5  # The α value used for combined similarity

    # Ranked results (sorted by the chosen ranking mode)
    similar_tracks: List[TrackSimilarityResult] = field(default_factory=list)

    # Level 1 stats: constellation lane (backwards compat)
    l1_candidates_found: int = 0
    l1_hash_matches_total: int = 0

    # Level 1 stats: constellation lane (new names)
    constellation_candidates_found: int = 0
    constellation_hash_matches_total: int = 0

    # Level 1 stats: vibe lane
    vibe_candidates_found: int = 0

    # Combined candidate stats
    total_unique_candidates: int = 0

    # Timing (backwards compat)
    l1_time_sec: float = 0.0
    l2_time_sec: float = 0.0
    total_time_sec: float = 0.0

    # Timing (new, more granular)
    level1_constellation_time_sec: float = 0.0
    level1_vibe_time_sec: float = 0.0
    level2_time_sec: float = 0.0

    # Debug
    debug: Dict[str, Any] = field(default_factory=dict)
