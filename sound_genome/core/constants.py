"""
Global constants for Sound Genome.

These values define the core behavior of the system. Changing them
requires incrementing version numbers and potentially reprocessing.
"""

from typing import List

# =============================================================================
# AUDIO PROCESSING
# =============================================================================

TARGET_SR: int = 22050
HOP_LENGTH: int = 512
N_FFT: int = 2048
TARGET_PEAK_DB: float = -1.0  # Normalize to -1 dBFS

# =============================================================================
# SEGMENTATION
# =============================================================================

# Base segment parameters (atomic unit)
BASE_SEGMENT_SEC: float = 2.0
BASE_HOP_SEC: float = 1.0  # 50% overlap

# Aggregated window sizes (computed from base segments)
WINDOW_SIZES_SEC: List[float] = [2.0, 4.0, 8.0, 16.0, 32.0]

# Silence detection
SILENCE_THRESHOLD_DB: float = -60.0
SILENCE_PERCENTILE: float = 5.0

# =============================================================================
# FEATURE EXTRACTION
# =============================================================================

N_MFCC: int = 13
N_CHROMA: int = 12
RHYTHM_FP_LENGTH: int = 20
ENERGY_ENVELOPE_LENGTH: int = 20

# =============================================================================
# FINGERPRINTING (Constellation)
# =============================================================================

# Spectrogram for constellation
CONSTELLATION_N_FFT: int = 2048
CONSTELLATION_HOP: int = 512

# Peak picking
PEAK_NEIGHBORHOOD_SIZE: int = 20  # frames
PEAK_MIN_AMPLITUDE_DB: float = -60.0
PEAK_MAX_PEAKS_PER_FRAME: int = 5

# Hash generation
HASH_FAN_OUT: int = 15  # number of target peaks per anchor
HASH_TARGET_T_MIN: int = 1  # min time delta in frames
HASH_TARGET_T_MAX: int = 63  # max time delta in frames (~1.5s at 22050/512)
HASH_TARGET_F_RANGE: int = 128  # frequency bin range for targets

# =============================================================================
# SIMILARITY SCORING
# =============================================================================

# Category weights (must sum to 1.0)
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
# MATCHING & MERGING
# =============================================================================

# Offset-lane parameters
MERGE_LANE_WIDTH_SEC: float = 1.0
MERGE_GAP_TOLERANCE_SEC: float = 1.0
MIN_MATCH_DURATION_SEC: float = 1.5

# Level 1 retrieval thresholds
MIN_HASH_MATCHES_FOR_CANDIDATE: int = 5
MAX_CANDIDATES_PER_QUERY: int = 100

# =============================================================================
# DYNAMIC EMBEDDING PARAMETERS
# =============================================================================

# Sub-bin count for trajectory features (per window size)
DYNAMIC_SUBBINS_2S: int = 16      # 125ms each for 2s segments
DYNAMIC_SUBBINS_16S: int = 64     # 250ms each for 16s windows
DYNAMIC_SUBBINS_32S: int = 128    # 250ms each for 32s windows

# Band-split frequency boundaries (Hz) for onset strength trajectories
# 4 bands: low, low-mid, high-mid, high
BAND_FREQ_LOW: float = 200.0
BAND_FREQ_LOW_MID: float = 800.0
BAND_FREQ_HIGH_MID: float = 4000.0
# High band extends to Nyquist (sr/2)

N_FREQUENCY_BANDS: int = 4

# Syncopation / beat grid parameters
SYNCOPATION_GRID_SUBDIVISION: int = 8  # 8th-note grid by default
SYNCOPATION_PHASE_SEARCH_STEPS: int = 16  # Number of phase offsets to try
MIN_TEMPO_BPM: float = 40.0
MAX_TEMPO_BPM: float = 240.0

# Swing/shuffle parameters
SWING_SUBDIVISION: int = 2  # Subdivisions per beat for swing analysis

# Track-level vibe descriptor dimensionality
VIBE_DESCRIPTOR_DIM: int = 128

# Dynamic similarity category weights (must sum to 1.0)
WEIGHT_DYN_ENERGY_ARC: float = 0.20
WEIGHT_DYN_BRIGHTNESS_ARC: float = 0.15
WEIGHT_DYN_ONSET_ARC: float = 0.15
WEIGHT_DYN_PITCH_MOTION: float = 0.15
WEIGHT_DYN_GROOVE: float = 0.20
WEIGHT_DYN_COUPLING: float = 0.15

# Sub-weights within dynamic groove category
W_GROOVE_BAND_ONSET: float = 0.40
W_GROOVE_SYNCOPATION: float = 0.35
W_GROOVE_SWING: float = 0.25

# Combined similarity default parameters
DEFAULT_STATIC_WEIGHT_ALPHA: float = 0.5  # For geometric blend

# Vibe retrieval thresholds
MIN_VIBE_SIMILARITY_FOR_CANDIDATE: float = 0.3
MAX_VIBE_CANDIDATES_PER_QUERY: int = 100

# =============================================================================
# VERSIONING
# =============================================================================

FINGERPRINT_VERSION: str = "fp_v1"
EMBEDDING_VERSION: str = "emb_v1"
DYNAMIC_EMBEDDING_VERSION: str = "dyn_v1"
VIBE_DESCRIPTOR_VERSION: str = "vibe_v1"
EMBEDDING_VERSION_V2: str = "emb_v2"
HARMONY_EMBEDDING_VERSION: str = "harm_v1"

# =============================================================================
# STATIC SIMILARITY v2: NEW CATEGORY WEIGHTS
# =============================================================================

# New static similarity category weights (must sum to 1.0)
WEIGHT_HARMONY: float = 0.45
WEIGHT_VOCAL: float = 0.15
WEIGHT_INSTRUMENT: float = 0.25
WEIGHT_LITERAL: float = 0.15

# Multi-scale blending weights for harmony (must sum to 1.0)
HARMONY_SCALE_W_32S: float = 0.35
HARMONY_SCALE_W_16S: float = 0.30
HARMONY_SCALE_W_8S: float = 0.20
HARMONY_SCALE_W_2S: float = 0.15

# Harmony scale windows for ingest-time extraction
HARMONY_WINDOW_SIZES_SEC: List[float] = [2.0, 8.0, 16.0, 32.0]

# Sub-feature weights within harmony at each scale
W_CHROMA_KEY_REL: float = 0.40
W_TONNETZ: float = 0.25
W_CHROMA_FLUX: float = 0.15
W_KEY_COMPAT: float = 0.20

# Vocal sub-weights
W_VOCAL_PRESENCE: float = 0.30
W_VOCAL_TIMBRE: float = 0.70

# Instrument (band-split timbre) sub-weights
W_BAND_LOW: float = 0.25
W_BAND_MID: float = 0.40
W_BAND_HIGH: float = 0.20
W_HARMONIC_RATIO: float = 0.15

# Band-split frequency boundaries for timbre
BAND_SPLIT_LOW_MAX_HZ: float = 250.0
BAND_SPLIT_MID_MAX_HZ: float = 4000.0

# Band timbre summary vector length per band
BAND_TIMBRE_DIM: int = 8

# Vocal frequency range for presence proxy
VOCAL_FREQ_LOW_HZ: float = 1000.0
VOCAL_FREQ_HIGH_HZ: float = 4000.0

# Tonnetz dimensionality (librosa.feature.tonnetz returns 6-dim)
TONNETZ_DIM: int = 6

# Vocal timbre embedding dimension (reuses N_MFCC)
VOCAL_TIMBRE_DIM: int = 13

# Static v2 similarity safety
MIN_STATIC_SIMILARITY_FLOOR: float = 0.02  # Minimum static score when any evidence exists

# =============================================================================
# STATIC FALLBACK: Track-level materials similarity (no alignment required)
# =============================================================================

# Fallback weights (separate from aligned weights for independent tuning)
# Used when computing track-level materials similarity without MNN alignment.
# Must sum to 1.0.
FALLBACK_WEIGHT_HARMONY: float = 0.45
FALLBACK_WEIGHT_VOCAL: float = 0.15
FALLBACK_WEIGHT_INSTRUMENT: float = 0.25
FALLBACK_WEIGHT_LITERAL: float = 0.15
