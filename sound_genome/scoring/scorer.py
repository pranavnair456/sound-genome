"""
Level 2 Scorer: Two-pass MNN selection + automatic cutoff + offset-lane clustering.

INVARIANT: This is the core matching logic. It must not change without
careful consideration, as it defines what "similar" means.

Algorithm:
1. Compute pairwise similarity matrices (static and dynamic)
2. Apply two-pass Mutual Nearest Neighbor (MNN) selection:
   - Pass 1: MNN on static similarity → structural_matches
   - Pass 2: MNN on dynamic similarity → vibe_matches
3. Compute automatic cutoff from MNN score distribution (per pass)
4. Group matches by offset lane
5. Merge within lanes (cross-window aggregation)
6. Compute three-view similarity for all matches (static, dynamic, combined)
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Tuple, Optional, Set
from collections import defaultdict

import numpy as np

from ..core.models import (
    Segment,
    SegmentEmbedding,
    DynamicEmbedding,
    ConstellationFingerprint,
    HarmonyEmbedding,
    SegmentMatch,
    MergedMatch,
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
    MERGE_LANE_WIDTH_SEC,
    MERGE_GAP_TOLERANCE_SEC,
    MIN_MATCH_DURATION_SEC,
    BASE_SEGMENT_SEC,
    BASE_HOP_SEC,
    WINDOW_SIZES_SEC,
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
    HARMONY_SCALE_W_2S,
    HARMONY_SCALE_W_8S,
    HARMONY_SCALE_W_16S,
    HARMONY_SCALE_W_32S,
    HARMONY_WINDOW_SIZES_SEC,
    MIN_STATIC_SIMILARITY_FLOOR,
)
from .similarity import (
    cosine_sim_matrix,
    scalar_sim_matrix,
    tempo_sim_matrix,
    trajectory_sim_matrix,
    syncopation_sim_matrix,
    swing_sim_matrix,
    combined_sim_matrix,
    compute_v2_similarity_matrices,
    key_compatibility_sim_matrix,
    chroma_rotation_max_sim_matrix,
)


@dataclass
class ScoringResult:
    """Result of Level 2 scoring for a single candidate track."""
    candidate_track_id: str
    raw_matches: List[SegmentMatch]
    merged_matches: List[MergedMatch]
    mnn_debug: Dict[str, Any]
    merge_debug: Dict[str, Any]

    # Two-pass MNN results (new)
    structural_matches: List[MergedMatch] = field(default_factory=list)
    vibe_matches: List[MergedMatch] = field(default_factory=list)
    static_mnn_debug: Dict[str, Any] = field(default_factory=dict)
    dynamic_mnn_debug: Dict[str, Any] = field(default_factory=dict)

    # v2 diagnostics
    v2_debug: Dict[str, Any] = field(default_factory=dict)


class Scorer:
    """
    Level 2 scorer implementing two-pass MNN selection and offset-lane clustering.

    This is an INVARIANT component - the algorithm must not change
    without careful version management.

    Two-pass MNN:
    - Pass 1: MNN on static similarity → structural_matches
    - Pass 2: MNN on dynamic similarity → vibe_matches

    All matches have three-view similarity: static, dynamic, combined.
    """

    def __init__(self, alpha: float = DEFAULT_STATIC_WEIGHT_ALPHA):
        """
        Initialize scorer.

        Args:
            alpha: Weight for static similarity in combined score (default 0.5)
        """
        self._alpha = alpha
        self._total_scorings = 0
        self._total_mnn_candidates = 0
        self._total_retained = 0

    def score_candidate(
        self,
        query_segments: List[Segment],
        query_embeddings: List[SegmentEmbedding],
        candidate_segments: List[Segment],
        candidate_embeddings: List[SegmentEmbedding],
        candidate_track_id: str,
        query_dynamic_embeddings: Optional[List[DynamicEmbedding]] = None,
        candidate_dynamic_embeddings: Optional[List[DynamicEmbedding]] = None,
        query_fingerprints: Optional[List[ConstellationFingerprint]] = None,
        candidate_fingerprints: Optional[List[ConstellationFingerprint]] = None,
        query_harmony_embeddings: Optional[Dict[float, List[HarmonyEmbedding]]] = None,
        candidate_harmony_embeddings: Optional[Dict[float, List[HarmonyEmbedding]]] = None,
    ) -> ScoringResult:
        """
        Score a candidate track against query segments with two-pass MNN.

        Args:
            query_segments: Query track segments (non-silent)
            query_embeddings: Query segment embeddings
            candidate_segments: Candidate track segments (non-silent)
            candidate_embeddings: Candidate segment embeddings
            candidate_track_id: ID of candidate track
            query_dynamic_embeddings: Dynamic embeddings for query (optional)
            candidate_dynamic_embeddings: Dynamic embeddings for candidate (optional)

        Returns:
            ScoringResult with raw matches, merged matches, structural matches,
            and vibe matches (if dynamic embeddings provided)
        """
        self._total_scorings += 1

        # Handle edge cases
        if not query_embeddings or not candidate_embeddings:
            return ScoringResult(
                candidate_track_id=candidate_track_id,
                raw_matches=[],
                merged_matches=[],
                mnn_debug={"note": "empty embeddings"},
                merge_debug={},
            )

        # Build feature arrays for vectorized computation
        query_features = self._build_feature_arrays(query_embeddings)
        cand_features = self._build_feature_arrays(candidate_embeddings)

        # Detect v2 capability
        query_v2_features = self._build_v2_feature_arrays(query_embeddings)
        cand_v2_features = self._build_v2_feature_arrays(candidate_embeddings)
        use_v2 = query_v2_features is not None and cand_v2_features is not None

        if use_v2:
            # V2 path: new static formula
            n_query = len(query_embeddings)
            n_cand = len(candidate_embeddings)

            # Literal similarity from fingerprint hash overlap
            literal_mat = np.zeros((n_query, n_cand), dtype=np.float64)
            if query_fingerprints and candidate_fingerprints:
                literal_mat = self._compute_literal_sim_matrix(
                    query_fingerprints, candidate_fingerprints
                )

            # Confidence-weighted chroma blending helper
            q_conf = query_v2_features["key_confidence"]
            c_conf = cand_v2_features["key_confidence"]
            avg_conf_mat = (q_conf[:, None] + c_conf[None, :]) / 2.0

            harmony_source = "2s_only"
            scales_used = []

            # Multi-scale harmony (if available)
            if query_harmony_embeddings and candidate_harmony_embeddings:
                harmony_mat, scales_used = self._compute_multiscale_harmony_matrix(
                    query_harmony_embeddings, candidate_harmony_embeddings,
                    n_query, n_cand,
                )
                harmony_source = "multiscale"
            else:
                # Fall back to 2s harmony only with rotation search blending
                kr_sim = cosine_sim_matrix(
                    query_v2_features["chroma_key_relative"],
                    cand_v2_features["chroma_key_relative"]
                )
                rot_sim = chroma_rotation_max_sim_matrix(
                    query_v2_features["chroma_mean"],
                    cand_v2_features["chroma_mean"]
                )
                chroma_sim = avg_conf_mat * kr_sim + (1.0 - avg_conf_mat) * rot_sim

                harmony_mat = (
                    W_CHROMA_KEY_REL * chroma_sim
                    + W_TONNETZ * cosine_sim_matrix(
                        query_v2_features["tonnetz_mean"],
                        cand_v2_features["tonnetz_mean"]
                    )
                    + W_CHROMA_FLUX * (
                        0.5 * scalar_sim_matrix(
                            query_v2_features["chroma_flux_mean"],
                            cand_v2_features["chroma_flux_mean"]
                        )
                        + 0.5 * scalar_sim_matrix(
                            query_v2_features["chroma_flux_std"],
                            cand_v2_features["chroma_flux_std"]
                        )
                    )
                    + W_KEY_COMPAT * key_compatibility_sim_matrix(
                        query_v2_features["key_index"],
                        cand_v2_features["key_index"]
                    )
                )
                scales_used = [2.0]

            # Vocal and instrument matrices from v2 features
            _, _, vocal_mat, instrument_mat, _ = compute_v2_similarity_matrices(
                query_v2_features, cand_v2_features, literal_mat
            )

            # Combine with multi-scale harmony
            static_mat = (
                WEIGHT_HARMONY * harmony_mat
                + WEIGHT_VOCAL * vocal_mat
                + WEIGHT_INSTRUMENT * instrument_mat
                + WEIGHT_LITERAL * literal_mat
            )

            # Apply floor to prevent hard-zero cascading
            static_mat = np.maximum(static_mat, MIN_STATIC_SIMILARITY_FLOOR)

            # v2 diagnostics
            v2_debug = {
                "v2_used": True,
                "harmony_source": harmony_source,
                "scales_used": scales_used,
                "n_query_segments": n_query,
                "n_cand_segments": n_cand,
                "harmony_mat_mean": round(float(np.mean(harmony_mat)), 6),
                "vocal_mat_mean": round(float(np.mean(vocal_mat)), 6),
                "instrument_mat_mean": round(float(np.mean(instrument_mat)), 6),
                "literal_mat_mean": round(float(np.mean(literal_mat)), 6),
                "static_mat_mean": round(float(np.mean(static_mat)), 6),
                "static_mat_min": round(float(np.min(static_mat)), 6),
                "avg_key_confidence_query": round(float(np.mean(q_conf)), 4),
                "avg_key_confidence_cand": round(float(np.mean(c_conf)), 4),
                "has_fingerprints": bool(query_fingerprints and candidate_fingerprints),
                "has_harmony_embeddings": bool(query_harmony_embeddings and candidate_harmony_embeddings),
            }

            # Create per-category matrices for match output
            pitch_mat = harmony_mat
            time_mat = np.zeros_like(static_mat)
            loudness_mat = np.zeros_like(static_mat)
            timbre_mat = instrument_mat
        else:
            # V1 fallback path
            static_mat, pitch_mat, time_mat, loudness_mat, timbre_mat = (
                self._compute_similarity_matrices(query_features, cand_features)
            )
            v2_debug = {"v2_used": False}

        # Check if we have dynamic embeddings
        has_dynamic = (
            query_dynamic_embeddings is not None
            and candidate_dynamic_embeddings is not None
            and len(query_dynamic_embeddings) > 0
            and len(candidate_dynamic_embeddings) > 0
        )

        dynamic_mat = None
        dynamic_components = None

        if has_dynamic:
            # Build segment_id to index mapping for alignment
            query_seg_to_idx = {e.segment_id: i for i, e in enumerate(query_dynamic_embeddings)}
            cand_seg_to_idx = {e.segment_id: i for i, e in enumerate(candidate_dynamic_embeddings)}

            # Build aligned dynamic embeddings list (matching static order)
            query_dyn_aligned = []
            for emb in query_embeddings:
                if emb.segment_id in query_seg_to_idx:
                    query_dyn_aligned.append(query_dynamic_embeddings[query_seg_to_idx[emb.segment_id]])
                else:
                    query_dyn_aligned.append(None)

            cand_dyn_aligned = []
            for emb in candidate_embeddings:
                if emb.segment_id in cand_seg_to_idx:
                    cand_dyn_aligned.append(candidate_dynamic_embeddings[cand_seg_to_idx[emb.segment_id]])
                else:
                    cand_dyn_aligned.append(None)

            # Check if all segments have dynamic embeddings
            if all(d is not None for d in query_dyn_aligned) and all(d is not None for d in cand_dyn_aligned):
                # Build dynamic feature arrays
                query_dyn_features = self._build_dynamic_feature_arrays(query_dyn_aligned)
                cand_dyn_features = self._build_dynamic_feature_arrays(cand_dyn_aligned)

                # Compute dynamic similarity matrices
                dynamic_mat, dynamic_components = self._compute_dynamic_similarity_matrices(
                    query_dyn_features, cand_dyn_features
                )
            else:
                has_dynamic = False

        # Compute combined similarity if dynamic available
        combined_mat = None
        if has_dynamic and dynamic_mat is not None:
            combined_mat = combined_sim_matrix(static_mat, dynamic_mat, self._alpha)

        # ===================================================================
        # PASS 1: MNN on static similarity → structural matches
        # ===================================================================
        raw_matches_static, static_mnn_debug = self._apply_mnn_selection(
            static_mat, pitch_mat, time_mat, loudness_mat, timbre_mat,
            query_segments, query_embeddings,
            candidate_segments, candidate_embeddings,
            candidate_track_id,
            dynamic_mat=dynamic_mat,
            combined_mat=combined_mat,
            dynamic_components=dynamic_components,
            match_type="structural",
        )

        self._total_mnn_candidates += static_mnn_debug.get("mnn_candidates", 0)
        self._total_retained += static_mnn_debug.get("retained_after_cutoff", 0)

        # Merge structural matches
        structural_matches, static_merge_debug = self._merge_matches(
            raw_matches_static, match_type="structural"
        )

        # ===================================================================
        # PASS 2: MNN on dynamic similarity → vibe matches (if available)
        # ===================================================================
        vibe_matches = []
        dynamic_mnn_debug = {}
        raw_matches_dynamic = []

        if has_dynamic and dynamic_mat is not None:
            # Use dynamic similarity for MNN selection
            raw_matches_dynamic, dynamic_mnn_debug = self._apply_mnn_selection_on_dynamic(
                dynamic_mat, static_mat,
                query_segments, query_embeddings,
                candidate_segments, candidate_embeddings,
                candidate_track_id,
                dynamic_components=dynamic_components,
                combined_mat=combined_mat,
                match_type="vibe",
            )

            # Merge vibe matches
            vibe_matches, dynamic_merge_debug = self._merge_matches(
                raw_matches_dynamic, match_type="vibe"
            )
        else:
            dynamic_mnn_debug = {"note": "no dynamic embeddings available"}

        # Combine raw matches from both passes (for backwards compatibility)
        all_raw_matches = raw_matches_static + raw_matches_dynamic
        all_merged, merge_debug = self._merge_matches(all_raw_matches)

        return ScoringResult(
            candidate_track_id=candidate_track_id,
            raw_matches=all_raw_matches,
            merged_matches=all_merged,
            mnn_debug=static_mnn_debug,  # For backwards compatibility
            merge_debug=merge_debug,
            structural_matches=structural_matches,
            vibe_matches=vibe_matches,
            static_mnn_debug=static_mnn_debug,
            dynamic_mnn_debug=dynamic_mnn_debug,
            v2_debug=v2_debug,
        )

    def _build_feature_arrays(
        self,
        embeddings: List[SegmentEmbedding],
    ) -> Dict[str, np.ndarray]:
        """Build feature arrays for vectorized similarity computation."""
        n = len(embeddings)

        chroma_mean = np.array([e.chroma_mean for e in embeddings])
        chroma_std = np.array([e.chroma_std for e in embeddings])
        mfcc_mean = np.array([e.mfcc_mean for e in embeddings])
        mfcc_std = np.array([e.mfcc_std for e in embeddings])
        rhythm_fp = np.array([e.rhythm_fingerprint for e in embeddings])
        energy_env = np.array([e.energy_envelope for e in embeddings])

        tempo = np.array([e.tempo for e in embeddings])
        onset_rate = np.array([e.onset_rate for e in embeddings])
        rms_mean = np.array([e.rms_mean for e in embeddings])
        rms_std = np.array([e.rms_std for e in embeddings])
        dynamic_range = np.array([e.dynamic_range for e in embeddings])
        sc_mean = np.array([e.spectral_centroid_mean for e in embeddings])
        sb_mean = np.array([e.spectral_bandwidth_mean for e in embeddings])
        sf_mean = np.array([e.spectral_flatness_mean for e in embeddings])

        return {
            "chroma_mean": chroma_mean,
            "chroma_std": chroma_std,
            "mfcc_mean": mfcc_mean,
            "mfcc_std": mfcc_std,
            "rhythm_fp": rhythm_fp,
            "energy_env": energy_env,
            "tempo": tempo,
            "onset_rate": onset_rate,
            "rms_mean": rms_mean,
            "rms_std": rms_std,
            "dynamic_range": dynamic_range,
            "sc_mean": sc_mean,
            "sb_mean": sb_mean,
            "sf_mean": sf_mean,
        }

    def _build_dynamic_feature_arrays(
        self,
        embeddings: List[DynamicEmbedding],
    ) -> Dict[str, np.ndarray]:
        """Build feature arrays for vectorized dynamic similarity computation."""
        n = len(embeddings)

        # Trajectory features (2D: n_segments x trajectory_dim)
        energy_traj = np.array([e.energy_trajectory for e in embeddings])
        brightness_traj = np.array([e.brightness_trajectory for e in embeddings])
        onset_traj = np.array([e.onset_density_trajectory for e in embeddings])
        chroma_flux_traj = np.array([e.chroma_flux_trajectory for e in embeddings])

        # Band onset trajectories
        band_low = np.array([e.band_onset_low for e in embeddings])
        band_low_mid = np.array([e.band_onset_low_mid for e in embeddings])
        band_high_mid = np.array([e.band_onset_high_mid for e in embeddings])
        band_high = np.array([e.band_onset_high for e in embeddings])

        # Scalar groove features
        sync_ratio = np.array([e.syncopation_ratio for e in embeddings])
        sync_phase = np.array([e.syncopation_phase for e in embeddings])
        swing_median = np.array([e.swing_median for e in embeddings])
        swing_iqr = np.array([e.swing_iqr for e in embeddings])

        # Coupling features
        eb_coupling = np.array([e.energy_brightness_coupling for e in embeddings])
        oe_coupling = np.array([e.onset_energy_coupling for e in embeddings])

        return {
            "energy_traj": energy_traj,
            "brightness_traj": brightness_traj,
            "onset_traj": onset_traj,
            "chroma_flux_traj": chroma_flux_traj,
            "band_low": band_low,
            "band_low_mid": band_low_mid,
            "band_high_mid": band_high_mid,
            "band_high": band_high,
            "sync_ratio": sync_ratio,
            "sync_phase": sync_phase,
            "swing_median": swing_median,
            "swing_iqr": swing_iqr,
            "eb_coupling": eb_coupling,
            "oe_coupling": oe_coupling,
        }

    def _compute_dynamic_similarity_matrices(
        self,
        fa: Dict[str, np.ndarray],
        fb: Dict[str, np.ndarray],
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Compute pairwise dynamic similarity matrices.

        Returns:
            (overall_dynamic_mat, component_matrices_dict)
        """
        # Energy arc similarity
        energy_arc_mat = trajectory_sim_matrix(fa["energy_traj"], fb["energy_traj"])

        # Brightness arc similarity
        brightness_arc_mat = trajectory_sim_matrix(fa["brightness_traj"], fb["brightness_traj"])

        # Onset arc similarity
        onset_arc_mat = trajectory_sim_matrix(fa["onset_traj"], fb["onset_traj"])

        # Pitch motion similarity
        pitch_motion_mat = trajectory_sim_matrix(fa["chroma_flux_traj"], fb["chroma_flux_traj"])

        # Band onset similarity (average across 4 bands)
        band_low_mat = trajectory_sim_matrix(fa["band_low"], fb["band_low"])
        band_low_mid_mat = trajectory_sim_matrix(fa["band_low_mid"], fb["band_low_mid"])
        band_high_mid_mat = trajectory_sim_matrix(fa["band_high_mid"], fb["band_high_mid"])
        band_high_mat = trajectory_sim_matrix(fa["band_high"], fb["band_high"])
        band_onset_mat = (band_low_mat + band_low_mid_mat + band_high_mid_mat + band_high_mat) / 4.0

        # Syncopation similarity
        sync_mat = syncopation_sim_matrix(
            fa["sync_ratio"], fa["sync_phase"],
            fb["sync_ratio"], fb["sync_phase"],
        )

        # Swing similarity
        swing_mat = swing_sim_matrix(
            fa["swing_median"], fa["swing_iqr"],
            fb["swing_median"], fb["swing_iqr"],
        )

        # Groove similarity (weighted combination)
        groove_mat = (
            W_GROOVE_BAND_ONSET * band_onset_mat
            + W_GROOVE_SYNCOPATION * sync_mat
            + W_GROOVE_SWING * swing_mat
        )

        # Coupling similarity
        eb_coupling_mat = scalar_sim_matrix(fa["eb_coupling"], fb["eb_coupling"])
        oe_coupling_mat = scalar_sim_matrix(fa["oe_coupling"], fb["oe_coupling"])
        coupling_mat = 0.5 * eb_coupling_mat + 0.5 * oe_coupling_mat

        # Overall dynamic similarity
        overall_mat = (
            WEIGHT_DYN_ENERGY_ARC * energy_arc_mat
            + WEIGHT_DYN_BRIGHTNESS_ARC * brightness_arc_mat
            + WEIGHT_DYN_ONSET_ARC * onset_arc_mat
            + WEIGHT_DYN_PITCH_MOTION * pitch_motion_mat
            + WEIGHT_DYN_GROOVE * groove_mat
            + WEIGHT_DYN_COUPLING * coupling_mat
        )

        components = {
            "energy_arc": energy_arc_mat,
            "brightness_arc": brightness_arc_mat,
            "onset_arc": onset_arc_mat,
            "pitch_motion": pitch_motion_mat,
            "groove": groove_mat,
            "coupling": coupling_mat,
        }

        return overall_mat, components

    def _compute_similarity_matrices(
        self,
        fa: Dict[str, np.ndarray],
        fb: Dict[str, np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute pairwise similarity matrices for all categories."""

        # Pitch
        pitch_mat = (
            W_CHROMA_MEAN * cosine_sim_matrix(fa["chroma_mean"], fb["chroma_mean"])
            + W_CHROMA_STD * cosine_sim_matrix(fa["chroma_std"], fb["chroma_std"])
        )

        # Time/Rhythm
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

        # Overall
        overall_mat = (
            WEIGHT_PITCH * pitch_mat
            + WEIGHT_TIME * time_mat
            + WEIGHT_LOUDNESS * loudness_mat
            + WEIGHT_TIMBRE * timbre_mat
        )

        return overall_mat, pitch_mat, time_mat, loudness_mat, timbre_mat

    def _apply_mnn_selection(
        self,
        overall_mat: np.ndarray,
        pitch_mat: np.ndarray,
        time_mat: np.ndarray,
        loudness_mat: np.ndarray,
        timbre_mat: np.ndarray,
        query_segments: List[Segment],
        query_embeddings: List[SegmentEmbedding],
        cand_segments: List[Segment],
        cand_embeddings: List[SegmentEmbedding],
        candidate_track_id: str,
        dynamic_mat: Optional[np.ndarray] = None,
        combined_mat: Optional[np.ndarray] = None,
        dynamic_components: Optional[Dict[str, np.ndarray]] = None,
        match_type: str = "structural",
    ) -> Tuple[List[SegmentMatch], Dict[str, Any]]:
        """
        Apply Mutual Nearest Neighbor selection with automatic cutoff.

        INVARIANT ALGORITHM:
        1. For each query segment i, find best candidate j (based on static similarity)
        2. For each candidate segment j, find best query i
        3. Keep only pairs where choice is mutual
        4. Cutoff = max(median + 1.0*std, 90th percentile) of MNN scores
        5. Retain only matches above cutoff
        6. Compute three-view similarity for retained matches

        Args:
            dynamic_mat: Dynamic similarity matrix (optional, for three-view output)
            combined_mat: Combined similarity matrix (optional)
            dynamic_components: Dynamic similarity component matrices (optional)
            match_type: "structural" or "vibe" for debug annotation
        """
        n_query, n_cand = overall_mat.shape
        debug: Dict[str, Any] = {
            "match_type": match_type,
            "n_query_segments": n_query,
            "n_candidate_segments": n_cand,
            "total_comparisons": n_query * n_cand,
        }

        if n_query == 0 or n_cand == 0:
            debug["mnn_candidates"] = 0
            debug["cutoff_rule"] = "N/A (empty)"
            debug["cutoff_value"] = None
            debug["retained_after_cutoff"] = 0
            return [], debug

        # Step 1: Best candidate for each query (using static similarity)
        best_cand_for_query = np.argmax(overall_mat, axis=1)

        # Step 2: Best query for each candidate
        best_query_for_cand = np.argmax(overall_mat, axis=0)

        # Step 3: Find mutual nearest neighbors
        mnn_pairs: List[Tuple[int, int]] = []
        for i in range(n_query):
            j = best_cand_for_query[i]
            if best_query_for_cand[j] == i:
                mnn_pairs.append((i, j))

        debug["mnn_candidates"] = len(mnn_pairs)

        if len(mnn_pairs) == 0:
            debug["cutoff_rule"] = "N/A (no MNN pairs)"
            debug["cutoff_value"] = None
            debug["retained_after_cutoff"] = 0
            return [], debug

        # Step 4: Compute automatic cutoff
        mnn_scores = np.array([overall_mat[i, j] for i, j in mnn_pairs])

        median_score = float(np.median(mnn_scores))
        std_score = float(np.std(mnn_scores))
        p90_score = float(np.percentile(mnn_scores, 90))

        # INVARIANT: cutoff = max(median + 1.0*std, p90)
        cutoff_option1 = median_score + 1.0 * std_score
        cutoff_option2 = p90_score
        cutoff = max(cutoff_option1, cutoff_option2)

        cutoff_rule = "median + 1.0*std" if cutoff_option1 >= cutoff_option2 else "90th percentile"

        debug["mnn_score_min"] = round(float(np.min(mnn_scores)), 6)
        debug["mnn_score_max"] = round(float(np.max(mnn_scores)), 6)
        debug["mnn_score_median"] = round(median_score, 6)
        debug["mnn_score_std"] = round(std_score, 6)
        debug["mnn_score_p90"] = round(p90_score, 6)
        debug["cutoff_option_median_std"] = round(cutoff_option1, 6)
        debug["cutoff_option_p90"] = round(cutoff_option2, 6)
        debug["cutoff_rule"] = cutoff_rule
        debug["cutoff_value"] = round(cutoff, 6)

        # Step 5: Retain matches above cutoff with three-view similarity
        raw_matches: List[SegmentMatch] = []
        for i, j in mnn_pairs:
            score = overall_mat[i, j]
            if score >= cutoff:
                q_seg = query_segments[i]
                c_seg = cand_segments[j]

                q_mid = (q_seg.start_sec + q_seg.end_sec) / 2.0
                c_mid = (c_seg.start_sec + c_seg.end_sec) / 2.0
                offset = c_mid - q_mid

                # Static similarity breakdown
                static_sim = round(float(overall_mat[i, j]), 6)

                # Dynamic similarity (if available)
                dynamic_sim = None
                dynamic_breakdown = {}
                if dynamic_mat is not None:
                    dynamic_sim = round(float(dynamic_mat[i, j]), 6)
                    if dynamic_components is not None:
                        for key, mat in dynamic_components.items():
                            dynamic_breakdown[key] = round(float(mat[i, j]), 6)

                # Combined similarity (if available)
                combined_sim = None
                if combined_mat is not None:
                    combined_sim = round(float(combined_mat[i, j]), 6)

                raw_matches.append(SegmentMatch(
                    query_segment_id=q_seg.segment_id,
                    query_start_sec=q_seg.start_sec,
                    query_end_sec=q_seg.end_sec,
                    candidate_segment_id=c_seg.segment_id,
                    candidate_track_id=candidate_track_id,
                    candidate_start_sec=c_seg.start_sec,
                    candidate_end_sec=c_seg.end_sec,
                    offset_sec=offset,
                    window_size_sec=BASE_SEGMENT_SEC,
                    similarity={
                        "overall": static_sim,
                        "pitch": round(float(pitch_mat[i, j]), 6),
                        "time": round(float(time_mat[i, j]), 6),
                        "loudness": round(float(loudness_mat[i, j]), 6),
                        "timbre": round(float(timbre_mat[i, j]), 6),
                    },
                    static_similarity=static_sim,
                    dynamic_similarity=dynamic_sim,
                    combined_similarity=combined_sim,
                    dynamic_breakdown=dynamic_breakdown if dynamic_breakdown else None,
                    match_type=match_type,
                ))

        debug["retained_after_cutoff"] = len(raw_matches)

        return raw_matches, debug

    def _apply_mnn_selection_on_dynamic(
        self,
        dynamic_mat: np.ndarray,
        static_mat: np.ndarray,
        query_segments: List[Segment],
        query_embeddings: List[SegmentEmbedding],
        cand_segments: List[Segment],
        cand_embeddings: List[SegmentEmbedding],
        candidate_track_id: str,
        dynamic_components: Optional[Dict[str, np.ndarray]] = None,
        combined_mat: Optional[np.ndarray] = None,
        match_type: str = "vibe",
    ) -> Tuple[List[SegmentMatch], Dict[str, Any]]:
        """
        Apply Mutual Nearest Neighbor selection based on dynamic similarity.

        This is Pass 2 of two-pass MNN, selecting matches that are
        mutually nearest based on dynamic (vibe) features.

        INVARIANT ALGORITHM:
        1. For each query segment i, find best candidate j (based on dynamic similarity)
        2. For each candidate segment j, find best query i
        3. Keep only pairs where choice is mutual
        4. Cutoff = max(median + 1.0*std, 90th percentile) of MNN scores
        5. Retain only matches above cutoff
        """
        n_query, n_cand = dynamic_mat.shape
        debug: Dict[str, Any] = {
            "match_type": match_type,
            "n_query_segments": n_query,
            "n_candidate_segments": n_cand,
            "total_comparisons": n_query * n_cand,
        }

        if n_query == 0 or n_cand == 0:
            debug["mnn_candidates"] = 0
            debug["cutoff_rule"] = "N/A (empty)"
            debug["cutoff_value"] = None
            debug["retained_after_cutoff"] = 0
            return [], debug

        # Step 1: Best candidate for each query (using dynamic similarity)
        best_cand_for_query = np.argmax(dynamic_mat, axis=1)

        # Step 2: Best query for each candidate
        best_query_for_cand = np.argmax(dynamic_mat, axis=0)

        # Step 3: Find mutual nearest neighbors
        mnn_pairs: List[Tuple[int, int]] = []
        for i in range(n_query):
            j = best_cand_for_query[i]
            if best_query_for_cand[j] == i:
                mnn_pairs.append((i, j))

        debug["mnn_candidates"] = len(mnn_pairs)

        if len(mnn_pairs) == 0:
            debug["cutoff_rule"] = "N/A (no MNN pairs)"
            debug["cutoff_value"] = None
            debug["retained_after_cutoff"] = 0
            return [], debug

        # Step 4: Compute automatic cutoff on dynamic scores
        mnn_scores = np.array([dynamic_mat[i, j] for i, j in mnn_pairs])

        median_score = float(np.median(mnn_scores))
        std_score = float(np.std(mnn_scores))
        p90_score = float(np.percentile(mnn_scores, 90))

        cutoff_option1 = median_score + 1.0 * std_score
        cutoff_option2 = p90_score
        cutoff = max(cutoff_option1, cutoff_option2)

        cutoff_rule = "median + 1.0*std" if cutoff_option1 >= cutoff_option2 else "90th percentile"

        debug["mnn_score_min"] = round(float(np.min(mnn_scores)), 6)
        debug["mnn_score_max"] = round(float(np.max(mnn_scores)), 6)
        debug["mnn_score_median"] = round(median_score, 6)
        debug["mnn_score_std"] = round(std_score, 6)
        debug["mnn_score_p90"] = round(p90_score, 6)
        debug["cutoff_option_median_std"] = round(cutoff_option1, 6)
        debug["cutoff_option_p90"] = round(cutoff_option2, 6)
        debug["cutoff_rule"] = cutoff_rule
        debug["cutoff_value"] = round(cutoff, 6)

        # Step 5: Retain matches above cutoff with three-view similarity
        raw_matches: List[SegmentMatch] = []
        for i, j in mnn_pairs:
            score = dynamic_mat[i, j]
            if score >= cutoff:
                q_seg = query_segments[i]
                c_seg = cand_segments[j]

                q_mid = (q_seg.start_sec + q_seg.end_sec) / 2.0
                c_mid = (c_seg.start_sec + c_seg.end_sec) / 2.0
                offset = c_mid - q_mid

                # Static similarity
                static_sim = round(float(static_mat[i, j]), 6)

                # Dynamic similarity and breakdown
                dynamic_sim = round(float(dynamic_mat[i, j]), 6)
                dynamic_breakdown = {}
                if dynamic_components is not None:
                    for key, mat in dynamic_components.items():
                        dynamic_breakdown[key] = round(float(mat[i, j]), 6)

                # Combined similarity
                combined_sim = None
                if combined_mat is not None:
                    combined_sim = round(float(combined_mat[i, j]), 6)

                raw_matches.append(SegmentMatch(
                    query_segment_id=q_seg.segment_id,
                    query_start_sec=q_seg.start_sec,
                    query_end_sec=q_seg.end_sec,
                    candidate_segment_id=c_seg.segment_id,
                    candidate_track_id=candidate_track_id,
                    candidate_start_sec=c_seg.start_sec,
                    candidate_end_sec=c_seg.end_sec,
                    offset_sec=offset,
                    window_size_sec=BASE_SEGMENT_SEC,
                    similarity={
                        "overall": dynamic_sim,  # For vibe matches, overall = dynamic
                        "static": static_sim,
                    },
                    static_similarity=static_sim,
                    dynamic_similarity=dynamic_sim,
                    combined_similarity=combined_sim,
                    dynamic_breakdown=dynamic_breakdown if dynamic_breakdown else None,
                    match_type=match_type,
                ))

        debug["retained_after_cutoff"] = len(raw_matches)

        return raw_matches, debug

    def _merge_matches(
        self,
        raw_matches: List[SegmentMatch],
        match_type: str = "combined",
    ) -> Tuple[List[MergedMatch], Dict[str, Any]]:
        """
        Merge raw matches using offset-lane-first clustering.

        INVARIANT ALGORITHM:
        1. Assign each match to a lane: lane_id = round(offset / lane_width)
        2. Within each lane, sort by query_start and merge sequentially
        3. Merge only if adjacent in both query and candidate
        4. Filter by MIN_MATCH_DURATION_SEC
        5. Rank by duration (descending), then similarity (descending)

        Args:
            raw_matches: List of segment matches to merge
            match_type: "structural", "vibe", or "combined" for annotation
        """
        debug: Dict[str, Any] = {
            "match_type": match_type,
            "lane_width_sec": MERGE_LANE_WIDTH_SEC,
            "n_input_matches": len(raw_matches),
            "n_lanes": 0,
            "matches_per_lane": {},
        }

        if not raw_matches:
            debug["total_merged"] = 0
            debug["total_after_filter"] = 0
            return [], debug

        # Step 1: Assign to lanes
        lanes: Dict[int, List[SegmentMatch]] = defaultdict(list)
        for m in raw_matches:
            lane_id = round(m.offset_sec / MERGE_LANE_WIDTH_SEC)
            lanes[lane_id].append(m)

        debug["n_lanes"] = len(lanes)
        debug["matches_per_lane"] = {str(k): len(v) for k, v in sorted(lanes.items())}

        # Step 2 & 3: Merge within each lane
        all_merged: List[MergedMatch] = []

        for lane_id, lane_matches in lanes.items():
            # Sort by query start
            lane_matches.sort(key=lambda m: m.query_start_sec)

            # Greedy sequential merge
            clusters: List[List[SegmentMatch]] = []

            for m in lane_matches:
                merged = False

                if clusters:
                    last_cluster = clusters[-1]

                    # Check adjacency with cluster bounds
                    cluster_q_end = max(x.query_end_sec for x in last_cluster)
                    cluster_c_start = min(x.candidate_start_sec for x in last_cluster)
                    cluster_c_end = max(x.candidate_end_sec for x in last_cluster)

                    q_adjacent = m.query_start_sec <= cluster_q_end + MERGE_GAP_TOLERANCE_SEC
                    c_adjacent = (
                        m.candidate_start_sec <= cluster_c_end + MERGE_GAP_TOLERANCE_SEC
                        and m.candidate_end_sec >= cluster_c_start - MERGE_GAP_TOLERANCE_SEC
                    )

                    if q_adjacent and c_adjacent:
                        last_cluster.append(m)
                        merged = True

                if not merged:
                    clusters.append([m])

            # Convert clusters to MergedMatch
            for cluster in clusters:
                q_start = min(m.query_start_sec for m in cluster)
                q_end = max(m.query_end_sec for m in cluster)
                c_start = min(m.candidate_start_sec for m in cluster)
                c_end = max(m.candidate_end_sec for m in cluster)

                duration_q = q_end - q_start
                duration_c = c_end - c_start
                duration = (duration_q + duration_c) / 2.0

                # Weighted average similarity
                total_weight = sum(m.window_size_sec for m in cluster)

                # Static similarity breakdown (for backwards compatibility)
                avg_sim: Dict[str, float] = {}
                for key in ("overall", "pitch", "time", "loudness", "timbre"):
                    if key in cluster[0].similarity:
                        val = sum(
                            m.similarity.get(key, 0.0) * m.window_size_sec for m in cluster
                        ) / max(total_weight, 1e-10)
                        avg_sim[key] = round(val, 6)

                # Three-view similarity (weighted averages)
                static_vals = [m.static_similarity for m in cluster if m.static_similarity is not None]
                dynamic_vals = [m.dynamic_similarity for m in cluster if m.dynamic_similarity is not None]
                combined_vals = [m.combined_similarity for m in cluster if m.combined_similarity is not None]

                avg_static = None
                avg_dynamic = None
                avg_combined = None

                if static_vals:
                    weights = [m.window_size_sec for m in cluster if m.static_similarity is not None]
                    total_w = sum(weights)
                    avg_static = round(
                        sum(s * w for s, w in zip(static_vals, weights)) / max(total_w, 1e-10), 6
                    )

                if dynamic_vals:
                    weights = [m.window_size_sec for m in cluster if m.dynamic_similarity is not None]
                    total_w = sum(weights)
                    avg_dynamic = round(
                        sum(d * w for d, w in zip(dynamic_vals, weights)) / max(total_w, 1e-10), 6
                    )

                if combined_vals:
                    weights = [m.window_size_sec for m in cluster if m.combined_similarity is not None]
                    total_w = sum(weights)
                    avg_combined = round(
                        sum(c * w for c, w in zip(combined_vals, weights)) / max(total_w, 1e-10), 6
                    )

                avg_offset = sum(m.offset_sec * m.window_size_sec for m in cluster) / max(total_weight, 1e-10)

                all_merged.append(MergedMatch(
                    query_start_sec=round(q_start, 3),
                    query_end_sec=round(q_end, 3),
                    candidate_track_id=cluster[0].candidate_track_id,
                    candidate_start_sec=round(c_start, 3),
                    candidate_end_sec=round(c_end, 3),
                    duration_sec=round(duration, 3),
                    offset_sec=round(avg_offset, 3),
                    lane_id=lane_id,
                    similarity=avg_sim,
                    constituent_matches=len(cluster),
                    window_sizes_used=[BASE_SEGMENT_SEC],
                    static_similarity=avg_static,
                    dynamic_similarity=avg_dynamic,
                    combined_similarity=avg_combined,
                    match_type=match_type,
                ))

        debug["total_merged"] = len(all_merged)

        # Step 4: Filter by minimum duration
        filtered = [m for m in all_merged if m.duration_sec >= MIN_MATCH_DURATION_SEC]
        debug["total_after_filter"] = len(filtered)

        # Step 5: Rank (use combined similarity if available, else static)
        def sort_key(m: MergedMatch):
            # Prefer combined, then static, then overall
            sim = m.combined_similarity or m.static_similarity or m.similarity.get("overall", 0.0)
            return (-m.duration_sec, -sim)

        filtered.sort(key=sort_key)
        for i, m in enumerate(filtered):
            m.rank = i + 1

        return filtered, debug

    def _build_v2_feature_arrays(
        self,
        embeddings: List[SegmentEmbedding],
    ) -> Optional[Dict[str, np.ndarray]]:
        """Build v2 feature arrays for vectorized similarity computation.
        Returns None if any embedding lacks v2 features (triggers v1 fallback)."""
        if not all(e.chroma_key_relative is not None for e in embeddings):
            return None

        return {
            "chroma_key_relative": np.array([e.chroma_key_relative for e in embeddings]),
            "chroma_mean": np.array([e.chroma_mean for e in embeddings]),
            "key_confidence": np.array([e.key_confidence for e in embeddings]),
            "tonnetz_mean": np.array([e.tonnetz_mean for e in embeddings]),
            "chroma_flux_mean": np.array([e.chroma_flux_mean for e in embeddings]),
            "chroma_flux_std": np.array([e.chroma_flux_std for e in embeddings]),
            "key_index": np.array([e.key_index for e in embeddings]),
            "vocal_presence": np.array([e.vocal_presence for e in embeddings]),
            "vocal_timbre": np.array([e.vocal_timbre_embedding for e in embeddings]),
            "band_low": np.array([e.band_timbre_low for e in embeddings]),
            "band_mid": np.array([e.band_timbre_mid for e in embeddings]),
            "band_high": np.array([e.band_timbre_high for e in embeddings]),
            "harmonic_ratio": np.array([e.harmonic_ratio for e in embeddings]),
        }

    def _compute_literal_sim_matrix(
        self,
        query_fingerprints: List[ConstellationFingerprint],
        candidate_fingerprints: List[ConstellationFingerprint],
    ) -> np.ndarray:
        """
        Compute literal audio similarity matrix from constellation hash overlap.
        For each (query_seg_i, cand_seg_j), count shared hash values and
        normalize by min(|hashes_i|, |hashes_j|).
        """
        n_q = len(query_fingerprints)
        n_c = len(candidate_fingerprints)
        literal_mat = np.zeros((n_q, n_c), dtype=np.float64)

        # Pre-build hash sets for each segment
        query_hash_sets = [set(h for _, h in fp.hashes) for fp in query_fingerprints]
        cand_hash_sets = [set(h for _, h in fp.hashes) for fp in candidate_fingerprints]

        for i in range(n_q):
            q_set = query_hash_sets[i]
            q_count = len(q_set)
            if q_count == 0:
                continue
            for j in range(n_c):
                c_set = cand_hash_sets[j]
                c_count = len(c_set)
                if c_count == 0:
                    continue
                overlap = len(q_set & c_set)
                denom = min(q_count, c_count)
                literal_mat[i, j] = overlap / denom

        return literal_mat

    def _compute_multiscale_harmony_matrix(
        self,
        query_harmony_embs: Dict[float, List[HarmonyEmbedding]],
        cand_harmony_embs: Dict[float, List[HarmonyEmbedding]],
        n_query_2s: int,
        n_cand_2s: int,
    ) -> Tuple[np.ndarray, List[float]]:
        """
        Compute multi-scale harmony matrix by blending 2s, 8s, 16s, 32s scales.
        For each scale, build a harmony similarity matrix with rotation search
        blended by key confidence, then upscale to the 2s segment grid.
        Blend with HARMONY_SCALE_W_* weights.

        Returns:
            (blended_harmony_matrix, scales_used) where scales_used lists
            which window sizes contributed to the blend.
        """
        scale_weights = {
            2.0: HARMONY_SCALE_W_2S,
            8.0: HARMONY_SCALE_W_8S,
            16.0: HARMONY_SCALE_W_16S,
            32.0: HARMONY_SCALE_W_32S,
        }

        blended = np.zeros((n_query_2s, n_cand_2s), dtype=np.float64)
        total_weight = 0.0
        scales_used: List[float] = []

        for ws in HARMONY_WINDOW_SIZES_SEC:
            q_embs = query_harmony_embs.get(ws, [])
            c_embs = cand_harmony_embs.get(ws, [])

            if not q_embs or not c_embs:
                continue

            w = scale_weights.get(ws, 0.0)
            if w <= 0:
                continue

            # Build feature arrays for this scale
            q_kr = np.array([e.chroma_key_relative for e in q_embs])
            c_kr = np.array([e.chroma_key_relative for e in c_embs])
            q_tonnetz = np.array([e.tonnetz_mean for e in q_embs])
            c_tonnetz = np.array([e.tonnetz_mean for e in c_embs])
            q_flux_m = np.array([e.chroma_flux_mean for e in q_embs])
            c_flux_m = np.array([e.chroma_flux_mean for e in c_embs])
            q_flux_s = np.array([e.chroma_flux_std for e in q_embs])
            c_flux_s = np.array([e.chroma_flux_std for e in c_embs])
            q_keys = np.array([e.key_index for e in q_embs])
            c_keys = np.array([e.key_index for e in c_embs])

            # Reconstruct raw chroma from key-relative + key_index
            q_raw_chroma = np.array([
                np.roll(e.chroma_key_relative, e.key_index % 12)
                for e in q_embs
            ])
            c_raw_chroma = np.array([
                np.roll(e.chroma_key_relative, e.key_index % 12)
                for e in c_embs
            ])

            # Key-relative cosine sim
            kr_sim = cosine_sim_matrix(q_kr, c_kr)

            # Rotation-search cosine sim (transposition-invariant)
            rot_sim = chroma_rotation_max_sim_matrix(q_raw_chroma, c_raw_chroma)

            # Confidence-weighted blend
            q_conf = np.array([
                e.key_confidence if e.key_confidence is not None else 0.5
                for e in q_embs
            ])
            c_conf = np.array([
                e.key_confidence if e.key_confidence is not None else 0.5
                for e in c_embs
            ])
            avg_conf = (q_conf[:, None] + c_conf[None, :]) / 2.0
            chroma_sim = avg_conf * kr_sim + (1.0 - avg_conf) * rot_sim

            # Compute harmony matrix at this scale
            harm_mat = (
                W_CHROMA_KEY_REL * chroma_sim
                + W_TONNETZ * cosine_sim_matrix(q_tonnetz, c_tonnetz)
                + W_CHROMA_FLUX * (
                    0.5 * scalar_sim_matrix(q_flux_m, c_flux_m)
                    + 0.5 * scalar_sim_matrix(q_flux_s, c_flux_s)
                )
                + W_KEY_COMPAT * key_compatibility_sim_matrix(q_keys, c_keys)
            )

            # Upscale to 2s grid using nearest-neighbor tiling
            upscaled = self._upscale_to_2s_grid(
                harm_mat, ws, n_query_2s, n_cand_2s, len(q_embs), len(c_embs)
            )

            blended += w * upscaled
            total_weight += w
            scales_used.append(ws)

        if total_weight > 0:
            blended /= total_weight

        return blended, scales_used

    def _upscale_to_2s_grid(
        self,
        mat: np.ndarray,
        window_sec: float,
        n_query_2s: int,
        n_cand_2s: int,
        n_query_ws: int,
        n_cand_ws: int,
    ) -> np.ndarray:
        """Upscale a similarity matrix from a larger window to the 2s segment grid."""
        if window_sec <= BASE_SEGMENT_SEC:
            # Already at 2s scale, just ensure size matches
            if mat.shape == (n_query_2s, n_cand_2s):
                return mat
            # Pad or truncate
            result = np.zeros((n_query_2s, n_cand_2s), dtype=np.float64)
            qn = min(mat.shape[0], n_query_2s)
            cn = min(mat.shape[1], n_cand_2s)
            result[:qn, :cn] = mat[:qn, :cn]
            return result

        # Number of 2s segments per window
        segs_per_window = max(1, int(window_sec / BASE_HOP_SEC))

        result = np.zeros((n_query_2s, n_cand_2s), dtype=np.float64)
        for qi in range(n_query_ws):
            q_start = qi * segs_per_window
            q_end = min(q_start + segs_per_window, n_query_2s)
            for ci in range(n_cand_ws):
                c_start = ci * segs_per_window
                c_end = min(c_start + segs_per_window, n_cand_2s)
                result[q_start:q_end, c_start:c_end] = mat[qi, ci]

        return result

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_scorings": self._total_scorings,
            "total_mnn_candidates": self._total_mnn_candidates,
            "total_retained": self._total_retained,
            "avg_retention_rate": (
                self._total_retained / max(1, self._total_mnn_candidates)
            ),
        }
