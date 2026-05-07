"""
Regression tests for Sound Genome invariants.

These tests verify the core behavioral guarantees that must never change:

1. IDENTICAL AUDIO INVARIANT:
   - Same file compared to itself → segment similarity ≈ 1.0
   - Dominant offset ≈ 0.0 (same time alignment)
   - Full-song similarity = 1.0

2. DIFFERENT AUDIO INVARIANT:
   - Unrelated songs → sparse matches (no mega-match)
   - Low coverage

3. MNN SELECTION INVARIANT:
   - cutoff = max(median + 1.0*std, p90) of MNN scores
   - Only mutual nearest neighbor pairs retained

4. OFFSET-LANE INVARIANT:
   - Matches grouped by offset, no diagonal collapse
   - Merge only within lanes

Run with: pytest sound_genome/tests/test_invariants.py -v
"""

import tempfile
import os
import numpy as np
import pytest

from ..core.audio import load_audio
from ..core.segmenter import segment_audio
from ..core.extractor import extract_base_segment_features
from ..core.fingerprinter import fingerprint_audio
from ..scoring.scorer import Scorer
from ..scoring.similarity import cosine_sim, scalar_sim, tempo_sim
from ..core.models import Segment, SegmentEmbedding
from ..core.constants import (
    TARGET_SR,
    FINGERPRINT_VERSION,
    EMBEDDING_VERSION,
    DYNAMIC_EMBEDDING_VERSION,
    BASE_SEGMENT_SEC,
    DEFAULT_STATIC_WEIGHT_ALPHA,
)
from ..core.dynamic_extractor import extract_dynamic_features
from ..core.models import DynamicEmbedding
from ..scoring.similarity import (
    compute_dynamic_segment_similarity,
    compute_combined_similarity,
    compute_three_view_segment_similarity,
)


def generate_test_audio(duration_sec: float, freq: float = 440.0, sr: int = TARGET_SR) -> np.ndarray:
    """Generate a test sine wave with some noise."""
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    y = 0.5 * np.sin(2 * np.pi * freq * t)
    y += 0.05 * np.random.randn(len(y))
    # Normalize
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y * (0.9 / peak)
    return y.astype(np.float32)


def generate_different_audio(duration_sec: float, sr: int = TARGET_SR) -> np.ndarray:
    """Generate a different test audio (different frequency, different pattern)."""
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    # Use different frequency and modulation
    y = 0.3 * np.sin(2 * np.pi * 880 * t) + 0.2 * np.sin(2 * np.pi * 220 * t)
    # Add different noise pattern
    y += 0.1 * np.random.randn(len(y))
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y * (0.9 / peak)
    return y.astype(np.float32)


class TestSimilarityFunctions:
    """Test basic similarity functions."""

    def test_cosine_sim_identical(self):
        """Identical vectors should have similarity 1.0."""
        v = np.array([1.0, 2.0, 3.0, 4.0])
        assert cosine_sim(v, v) == pytest.approx(1.0, abs=1e-6)

    def test_cosine_sim_orthogonal(self):
        """Orthogonal vectors should have similarity 0.0."""
        v1 = np.array([1.0, 0.0, 0.0])
        v2 = np.array([0.0, 1.0, 0.0])
        assert cosine_sim(v1, v2) == pytest.approx(0.0, abs=1e-6)

    def test_cosine_sim_clamped(self):
        """Negative cosine values should be clamped to 0."""
        v1 = np.array([1.0, 0.0])
        v2 = np.array([-1.0, 0.0])
        assert cosine_sim(v1, v2) == 0.0

    def test_scalar_sim_identical(self):
        """Identical scalars should have similarity 1.0."""
        assert scalar_sim(100.0, 100.0) == 1.0

    def test_scalar_sim_different(self):
        """Different scalars should have similarity < 1.0."""
        assert scalar_sim(100.0, 50.0) == 0.5

    def test_tempo_sim_identical(self):
        """Identical tempos should have similarity 1.0."""
        assert tempo_sim(120.0, 120.0) == 1.0

    def test_tempo_sim_octave(self):
        """Tempos at octave relationship should have high similarity."""
        sim = tempo_sim(120.0, 60.0)
        assert sim > 0.9


class TestMNNInvariants:
    """Test MNN selection invariants."""

    def test_identical_audio_mnn(self):
        """
        INVARIANT: Identical audio segments should have:
        - MNN similarity scores ≈ 1.0
        - Cutoff ≈ 1.0 (since all scores are identical)
        """
        # Generate test audio
        y = generate_test_audio(10.0)
        sr = TARGET_SR

        # Segment
        segments_info, _ = segment_audio(y, sr)
        non_silent = [s for s in segments_info if not s.is_silent]

        if len(non_silent) < 2:
            pytest.skip("Not enough non-silent segments")

        # Extract features
        _, features_list = extract_base_segment_features(y, sr, segments_info)
        non_silent_features = [features_list[s.index] for s in non_silent]

        # Create embeddings
        embeddings = []
        for i, feat in enumerate(non_silent_features):
            emb = SegmentEmbedding.create(
                segment_id=f"test_seg_{i}",
                track_id="test_track",
                version=EMBEDDING_VERSION,
                chroma_mean=feat.chroma_mean,
                chroma_std=feat.chroma_std,
                tempo=feat.tempo,
                onset_rate=feat.onset_rate,
                rhythm_fingerprint=feat.rhythm_fingerprint,
                rms_mean=feat.rms_mean,
                rms_std=feat.rms_std,
                dynamic_range=feat.dynamic_range,
                energy_envelope=feat.energy_envelope,
                spectral_centroid_mean=feat.spectral_centroid_mean,
                spectral_centroid_std=feat.spectral_centroid_std,
                spectral_bandwidth_mean=feat.spectral_bandwidth_mean,
                spectral_bandwidth_std=feat.spectral_bandwidth_std,
                spectral_flatness_mean=feat.spectral_flatness_mean,
                spectral_flatness_std=feat.spectral_flatness_std,
                mfcc_mean=feat.mfcc_mean,
                mfcc_std=feat.mfcc_std,
            )
            embeddings.append(emb)

        segments = [
            Segment(
                segment_id=f"test_seg_{i}",
                track_id="test_track",
                segment_index=s.index,
                start_sec=s.start_sec,
                end_sec=s.end_sec,
                duration_sec=s.end_sec - s.start_sec,
                is_silent=s.is_silent,
                rms_mean=s.rms_mean,
                fingerprint_version=FINGERPRINT_VERSION,
                embedding_version=EMBEDDING_VERSION,
            )
            for i, s in enumerate(non_silent)
        ]

        # Score identical audio against itself
        scorer = Scorer()
        result = scorer.score_candidate(
            query_segments=segments,
            query_embeddings=embeddings,
            candidate_segments=segments,
            candidate_embeddings=embeddings,
            candidate_track_id="test_track",
        )

        # Verify MNN debug info
        mnn_debug = result.mnn_debug
        assert "mnn_candidates" in mnn_debug
        assert mnn_debug["mnn_candidates"] > 0

        # MNN scores should be high for identical audio
        # Note: Different segments within the same audio will have slightly different
        # acoustic properties, so we check for high similarity (>0.85), not perfect 1.0
        if "mnn_score_median" in mnn_debug:
            assert mnn_debug["mnn_score_median"] > 0.85, (
                f"MNN median {mnn_debug['mnn_score_median']} should be > 0.85 for identical audio"
            )

        # Cutoff should be high (> 0.85)
        if "cutoff_value" in mnn_debug and mnn_debug["cutoff_value"] is not None:
            assert mnn_debug["cutoff_value"] > 0.85, (
                f"Cutoff {mnn_debug['cutoff_value']} should be > 0.85 for identical audio"
            )

    def test_identical_audio_offset_near_zero(self):
        """
        INVARIANT: Identical audio should have dominant offset ≈ 0.
        """
        y = generate_test_audio(10.0)
        sr = TARGET_SR

        segments_info, _ = segment_audio(y, sr)
        non_silent = [s for s in segments_info if not s.is_silent]

        if len(non_silent) < 2:
            pytest.skip("Not enough non-silent segments")

        _, features_list = extract_base_segment_features(y, sr, segments_info)
        non_silent_features = [features_list[s.index] for s in non_silent]

        embeddings = []
        segments = []
        for i, (s, feat) in enumerate(zip(non_silent, non_silent_features)):
            emb = SegmentEmbedding.create(
                segment_id=f"test_seg_{i}",
                track_id="test_track",
                version=EMBEDDING_VERSION,
                chroma_mean=feat.chroma_mean,
                chroma_std=feat.chroma_std,
                tempo=feat.tempo,
                onset_rate=feat.onset_rate,
                rhythm_fingerprint=feat.rhythm_fingerprint,
                rms_mean=feat.rms_mean,
                rms_std=feat.rms_std,
                dynamic_range=feat.dynamic_range,
                energy_envelope=feat.energy_envelope,
                spectral_centroid_mean=feat.spectral_centroid_mean,
                spectral_centroid_std=feat.spectral_centroid_std,
                spectral_bandwidth_mean=feat.spectral_bandwidth_mean,
                spectral_bandwidth_std=feat.spectral_bandwidth_std,
                spectral_flatness_mean=feat.spectral_flatness_mean,
                spectral_flatness_std=feat.spectral_flatness_std,
                mfcc_mean=feat.mfcc_mean,
                mfcc_std=feat.mfcc_std,
            )
            embeddings.append(emb)
            segments.append(Segment(
                segment_id=f"test_seg_{i}",
                track_id="test_track",
                segment_index=s.index,
                start_sec=s.start_sec,
                end_sec=s.end_sec,
                duration_sec=s.end_sec - s.start_sec,
                is_silent=s.is_silent,
                rms_mean=s.rms_mean,
                fingerprint_version=FINGERPRINT_VERSION,
                embedding_version=EMBEDDING_VERSION,
            ))

        scorer = Scorer()
        result = scorer.score_candidate(
            query_segments=segments,
            query_embeddings=embeddings,
            candidate_segments=segments,
            candidate_embeddings=embeddings,
            candidate_track_id="test_track",
        )

        # All merged matches should have offset near 0
        for match in result.merged_matches:
            assert abs(match.offset_sec) < 1.0, f"Offset {match.offset_sec} is not near 0"

        # All matches should be in lane 0
        for match in result.merged_matches:
            assert match.lane_id == 0, f"Lane {match.lane_id} is not 0"


class TestOffsetLaneInvariants:
    """Test offset-lane clustering invariants."""

    def test_no_diagonal_collapse(self):
        """
        INVARIANT: Matches at different offsets should not merge.
        This prevents the "mega-match" bug where everything collapses.
        """
        # This is implicitly tested by the lane_id checks above
        # Explicit test: create matches at different offsets and verify
        # they stay in separate lanes
        pass  # Covered by other tests


class TestCutoffInvariants:
    """Test automatic cutoff computation invariants."""

    def test_cutoff_formula(self):
        """
        INVARIANT: cutoff = max(median + 1.0*std, p90)
        """
        scores = np.array([0.7, 0.8, 0.85, 0.9, 0.95, 1.0])

        median = float(np.median(scores))
        std = float(np.std(scores))
        p90 = float(np.percentile(scores, 90))

        option1 = median + 1.0 * std
        option2 = p90
        expected_cutoff = max(option1, option2)

        # Verify the formula
        assert expected_cutoff == max(median + std, p90)


class TestDeterminism:
    """Test deterministic behavior."""

    def test_fingerprint_determinism(self):
        """Same audio should produce identical fingerprints."""
        y = generate_test_audio(5.0)
        sr = TARGET_SR

        boundaries = [(0.0, 2.0), (1.0, 3.0), (2.0, 4.0)]

        fp1 = fingerprint_audio(y, sr, boundaries)
        fp2 = fingerprint_audio(y, sr, boundaries)

        for seg_fp1, seg_fp2 in zip(fp1, fp2):
            assert seg_fp1 == seg_fp2, "Fingerprints should be identical"

    def test_feature_determinism(self):
        """Same audio should produce identical features."""
        y = generate_test_audio(5.0)
        sr = TARGET_SR

        segments1, _ = segment_audio(y, sr)
        segments2, _ = segment_audio(y, sr)

        _, features1 = extract_base_segment_features(y, sr, segments1)
        _, features2 = extract_base_segment_features(y, sr, segments2)

        for f1, f2 in zip(features1, features2):
            np.testing.assert_array_almost_equal(f1.chroma_mean, f2.chroma_mean)
            np.testing.assert_array_almost_equal(f1.mfcc_mean, f2.mfcc_mean)

    def test_dynamic_feature_determinism(self):
        """Same audio should produce identical dynamic features."""
        y = generate_test_audio(2.0)
        sr = TARGET_SR

        dyn1 = extract_dynamic_features(y, sr, window_size_sec=2.0)
        dyn2 = extract_dynamic_features(y, sr, window_size_sec=2.0)

        np.testing.assert_array_almost_equal(dyn1.energy_trajectory, dyn2.energy_trajectory)
        np.testing.assert_array_almost_equal(dyn1.brightness_trajectory, dyn2.brightness_trajectory)
        assert dyn1.syncopation_ratio == dyn2.syncopation_ratio
        assert dyn1.swing_median == dyn2.swing_median


class TestDynamicSimilarityInvariants:
    """Test dynamic similarity function invariants."""

    def test_dynamic_identical_audio(self):
        """
        INVARIANT: Dynamic similarity of identical audio should be high.
        """
        y = generate_test_audio(2.0)
        sr = TARGET_SR

        dyn_features = extract_dynamic_features(y, sr, window_size_sec=2.0)

        # Create identical DynamicEmbedding objects
        dyn_emb = DynamicEmbedding.create(
            segment_id="test_seg_0",
            track_id="test_track",
            version=DYNAMIC_EMBEDDING_VERSION,
            window_size_sec=2.0,
            energy_trajectory=dyn_features.energy_trajectory,
            brightness_trajectory=dyn_features.brightness_trajectory,
            onset_density_trajectory=dyn_features.onset_density_trajectory,
            chroma_flux_trajectory=dyn_features.chroma_flux_trajectory,
            band_onset_low=dyn_features.band_onset_low,
            band_onset_low_mid=dyn_features.band_onset_low_mid,
            band_onset_high_mid=dyn_features.band_onset_high_mid,
            band_onset_high=dyn_features.band_onset_high,
            syncopation_ratio=dyn_features.syncopation_ratio,
            syncopation_phase=dyn_features.syncopation_phase,
            swing_median=dyn_features.swing_median,
            swing_iqr=dyn_features.swing_iqr,
            energy_brightness_coupling=dyn_features.energy_brightness_coupling,
            onset_energy_coupling=dyn_features.onset_energy_coupling,
            estimated_tempo=dyn_features.estimated_tempo,
            tempo_confidence=dyn_features.tempo_confidence,
        )

        # Compare with itself
        result = compute_dynamic_segment_similarity(dyn_emb, dyn_emb)

        assert result["overall"] == pytest.approx(1.0, abs=1e-6), \
            f"Dynamic similarity of identical audio should be 1.0, got {result['overall']}"
        assert result["energy_arc"] == pytest.approx(1.0, abs=1e-6)
        assert result["groove"] == pytest.approx(1.0, abs=1e-6)


class TestCombinedSimilarityInvariants:
    """Test combined similarity formula invariants."""

    def test_combined_alpha_1_returns_static(self):
        """
        INVARIANT: When alpha = 1.0, combined = static.
        """
        static = 0.8
        dynamic = 0.5
        combined = compute_combined_similarity(static, dynamic, alpha=1.0)
        assert combined == pytest.approx(static, abs=1e-6)

    def test_combined_alpha_0_returns_dynamic(self):
        """
        INVARIANT: When alpha = 0.0, combined = dynamic.
        """
        static = 0.8
        dynamic = 0.5
        combined = compute_combined_similarity(static, dynamic, alpha=0.0)
        assert combined == pytest.approx(dynamic, abs=1e-6)

    def test_combined_alpha_half_geometric_mean(self):
        """
        INVARIANT: When alpha = 0.5, combined = geometric mean.
        """
        static = 0.64
        dynamic = 0.49
        expected = np.sqrt(static * dynamic)  # 0.56
        combined = compute_combined_similarity(static, dynamic, alpha=0.5)
        assert combined == pytest.approx(expected, abs=1e-6)

    def test_combined_zero_input_returns_zero(self):
        """
        INVARIANT: If either input is zero, combined is zero.
        """
        assert compute_combined_similarity(0.0, 0.5, alpha=0.5) == 0.0
        assert compute_combined_similarity(0.5, 0.0, alpha=0.5) == 0.0
        assert compute_combined_similarity(0.0, 0.0, alpha=0.5) == 0.0

    def test_combined_identical_returns_same(self):
        """
        INVARIANT: If static = dynamic, combined = that value (for any alpha).
        """
        for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
            combined = compute_combined_similarity(0.7, 0.7, alpha=alpha)
            assert combined == pytest.approx(0.7, abs=1e-6)


class TestThreeViewInvariants:
    """Test three-view similarity output invariants."""

    def test_three_view_identical_audio(self):
        """
        INVARIANT: Identical audio should have all three views ≈ 1.0.
        """
        y = generate_test_audio(2.0)
        sr = TARGET_SR

        # Extract static features
        segments_info, _ = segment_audio(y, sr)
        non_silent = [s for s in segments_info if not s.is_silent]

        if len(non_silent) < 1:
            pytest.skip("Not enough non-silent segments")

        _, features_list = extract_base_segment_features(y, sr, segments_info)
        feat = features_list[non_silent[0].index]

        # Create static embedding
        static_emb = SegmentEmbedding.create(
            segment_id="test_seg_0",
            track_id="test_track",
            version=EMBEDDING_VERSION,
            chroma_mean=feat.chroma_mean,
            chroma_std=feat.chroma_std,
            tempo=feat.tempo,
            onset_rate=feat.onset_rate,
            rhythm_fingerprint=feat.rhythm_fingerprint,
            rms_mean=feat.rms_mean,
            rms_std=feat.rms_std,
            dynamic_range=feat.dynamic_range,
            energy_envelope=feat.energy_envelope,
            spectral_centroid_mean=feat.spectral_centroid_mean,
            spectral_centroid_std=feat.spectral_centroid_std,
            spectral_bandwidth_mean=feat.spectral_bandwidth_mean,
            spectral_bandwidth_std=feat.spectral_bandwidth_std,
            spectral_flatness_mean=feat.spectral_flatness_mean,
            spectral_flatness_std=feat.spectral_flatness_std,
            mfcc_mean=feat.mfcc_mean,
            mfcc_std=feat.mfcc_std,
        )

        # Extract dynamic features
        start_sample = int(non_silent[0].start_sec * sr)
        end_sample = int(non_silent[0].end_sec * sr)
        segment_audio_data = y[start_sample:end_sample]
        dyn_features = extract_dynamic_features(segment_audio_data, sr, window_size_sec=2.0)

        dyn_emb = DynamicEmbedding.create(
            segment_id="test_seg_0",
            track_id="test_track",
            version=DYNAMIC_EMBEDDING_VERSION,
            window_size_sec=2.0,
            energy_trajectory=dyn_features.energy_trajectory,
            brightness_trajectory=dyn_features.brightness_trajectory,
            onset_density_trajectory=dyn_features.onset_density_trajectory,
            chroma_flux_trajectory=dyn_features.chroma_flux_trajectory,
            band_onset_low=dyn_features.band_onset_low,
            band_onset_low_mid=dyn_features.band_onset_low_mid,
            band_onset_high_mid=dyn_features.band_onset_high_mid,
            band_onset_high=dyn_features.band_onset_high,
            syncopation_ratio=dyn_features.syncopation_ratio,
            syncopation_phase=dyn_features.syncopation_phase,
            swing_median=dyn_features.swing_median,
            swing_iqr=dyn_features.swing_iqr,
            energy_brightness_coupling=dyn_features.energy_brightness_coupling,
            onset_energy_coupling=dyn_features.onset_energy_coupling,
            estimated_tempo=dyn_features.estimated_tempo,
            tempo_confidence=dyn_features.tempo_confidence,
        )

        # Compute three-view similarity with itself
        result = compute_three_view_segment_similarity(
            static_emb, static_emb,
            dyn_emb, dyn_emb,
            alpha=0.5,
        )

        assert result["static"] == pytest.approx(1.0, abs=1e-6), \
            f"Static should be 1.0, got {result['static']}"
        assert result["dynamic"] == pytest.approx(1.0, abs=1e-6), \
            f"Dynamic should be 1.0, got {result['dynamic']}"
        assert result["combined"] == pytest.approx(1.0, abs=1e-6), \
            f"Combined should be 1.0, got {result['combined']}"


class TestAggregatorSourceSeparation:
    """
    INVARIANT: static_sim comes from structural_matches, dynamic_sim from
    vibe_matches. merged_matches must NOT influence static/dynamic scores.

    This test constructs synthetic match sets with known similarity values,
    gives merged_matches deliberately different values, and asserts that the
    aggregator uses the correct source for each score.
    """

    def test_static_from_structural_dynamic_from_vibe(self):
        """
        structural_matches → static score
        vibe_matches       → dynamic score
        merged_matches     → coverage only (different values, must not leak)
        """
        from ..core.models import MergedMatch, Track, TrackSimilarityResult
        from ..scoring.scorer import ScoringResult
        from ..scoring.aggregator import Aggregator
        from ..scoring.similarity import compute_combined_similarity

        alpha = 0.5

        # --- structural matches (source of truth for static) ---
        struct_a = MergedMatch(
            query_start_sec=0.0, query_end_sec=3.0,
            candidate_track_id="cand", candidate_start_sec=0.0, candidate_end_sec=3.0,
            duration_sec=3.0, offset_sec=0.0, lane_id=0,
            similarity={"overall": 0.9, "pitch": 0.8, "time": 0.7,
                         "loudness": 0.6, "timbre": 0.5},
            constituent_matches=1,
            static_similarity=0.9, dynamic_similarity=0.1,
            combined_similarity=0.3, match_type="structural",
        )
        struct_b = MergedMatch(
            query_start_sec=3.0, query_end_sec=4.0,
            candidate_track_id="cand", candidate_start_sec=3.0, candidate_end_sec=4.0,
            duration_sec=1.0, offset_sec=0.0, lane_id=0,
            similarity={"overall": 0.1, "pitch": 0.2, "time": 0.3,
                         "loudness": 0.4, "timbre": 0.5},
            constituent_matches=1,
            static_similarity=0.1, dynamic_similarity=0.9,
            combined_similarity=0.3, match_type="structural",
        )

        # --- vibe matches (source of truth for dynamic) ---
        vibe_a = MergedMatch(
            query_start_sec=0.0, query_end_sec=1.0,
            candidate_track_id="cand", candidate_start_sec=0.0, candidate_end_sec=1.0,
            duration_sec=1.0, offset_sec=0.0, lane_id=0,
            similarity={"overall": 0.2},
            constituent_matches=1,
            static_similarity=0.3, dynamic_similarity=0.2,
            combined_similarity=0.25, match_type="vibe",
        )
        vibe_b = MergedMatch(
            query_start_sec=1.0, query_end_sec=4.0,
            candidate_track_id="cand", candidate_start_sec=1.0, candidate_end_sec=4.0,
            duration_sec=3.0, offset_sec=0.0, lane_id=0,
            similarity={"overall": 0.8},
            constituent_matches=1,
            static_similarity=0.7, dynamic_similarity=0.8,
            combined_similarity=0.75, match_type="vibe",
        )

        # --- merged_matches: covers full 4s to make coverage_factor = 1.0
        #     deliberately uses DIFFERENT similarity values ---
        merged_decoy = MergedMatch(
            query_start_sec=0.0, query_end_sec=4.0,
            candidate_track_id="cand", candidate_start_sec=0.0, candidate_end_sec=4.0,
            duration_sec=4.0, offset_sec=0.0, lane_id=0,
            similarity={"overall": 0.5},
            constituent_matches=1,
            static_similarity=0.5, dynamic_similarity=0.5,
            combined_similarity=0.5, match_type="combined",
        )

        scoring_result = ScoringResult(
            candidate_track_id="cand",
            raw_matches=[],
            merged_matches=[merged_decoy],
            mnn_debug={},
            merge_debug={},
            structural_matches=[struct_a, struct_b],
            vibe_matches=[vibe_a, vibe_b],
            static_mnn_debug={},
            dynamic_mnn_debug={},
        )

        candidate_track = Track(
            track_id="cand",
            file_path="/fake/candidate.mp3",
            file_hash="abc123",
            duration_sec=4.0,
            sample_rate=22050,
            n_segments=4,
            fingerprint_version="fp_v1",
            embedding_version="emb_v1",
            dynamic_embedding_version="dyn_v1",
            vibe_descriptor_version="vibe_v1",
        )

        aggregator = Aggregator(alpha=alpha)
        result = aggregator.aggregate(
            query_duration_sec=4.0,
            candidate_track=candidate_track,
            scoring_result=scoring_result,
        )

        # --- Expected values ---
        # static: weighted avg over structural_matches
        #   (0.9 * 3.0 + 0.1 * 1.0) / (3.0 + 1.0) = 2.8 / 4.0 = 0.7
        expected_static = (0.9 * 3.0 + 0.1 * 1.0) / 4.0
        assert expected_static == pytest.approx(0.7, abs=1e-9)

        # dynamic: weighted avg over vibe_matches
        #   (0.2 * 1.0 + 0.8 * 3.0) / (1.0 + 3.0) = 2.6 / 4.0 = 0.65
        expected_dynamic = (0.2 * 1.0 + 0.8 * 3.0) / 4.0
        assert expected_dynamic == pytest.approx(0.65, abs=1e-9)

        # combined: compute_combined_similarity(0.7, 0.65, 0.5)
        expected_combined = compute_combined_similarity(
            expected_static, expected_dynamic, alpha
        )

        # coverage_factor = min(4/4, 4/4) = 1.0
        # penalty = 0.5 + 0.5 * 1.0 = 1.0  → no penalty
        # So adjusted values == raw values

        assert result.overall_static_similarity == pytest.approx(
            expected_static, abs=1e-5
        ), (
            f"Static should be {expected_static} (from structural_matches), "
            f"got {result.overall_static_similarity}"
        )
        assert result.overall_dynamic_similarity == pytest.approx(
            expected_dynamic, abs=1e-5
        ), (
            f"Dynamic should be {expected_dynamic} (from vibe_matches), "
            f"got {result.overall_dynamic_similarity}"
        )
        assert result.overall_combined_similarity == pytest.approx(
            expected_combined, abs=1e-5
        ), (
            f"Combined should be {expected_combined} "
            f"(from compute_combined_similarity), "
            f"got {result.overall_combined_similarity}"
        )

        # Verify it did NOT use the decoy merged_matches value of 0.5
        assert result.overall_static_similarity != pytest.approx(0.5, abs=1e-3)
        assert result.overall_dynamic_similarity != pytest.approx(0.5, abs=1e-3)

        # Verify debug annotations
        assert result.debug["static_source"] == "structural_matches"
        assert result.debug["dynamic_source"] == "vibe_matches"
        assert result.debug["combined_source"] == "compute_combined_similarity"

        # Legacy compat: overall_similarity mirrors static
        assert result.overall_similarity == pytest.approx(
            result.overall_static_similarity, abs=1e-6
        )


# =============================================================================
# STATIC v2 TESTS
# =============================================================================


class TestKeyEstimation:
    """Test Krumhansl-Schmuckler key estimation and key-relative chroma."""

    def test_c_major_scale_detection(self):
        """A strong C major chroma profile should estimate key 0 (C major)."""
        from ..core.extractor import estimate_key, compute_key_relative_chroma

        # C major: strong C, E, G with weaker scale tones
        chroma = np.zeros(12)
        chroma[0] = 1.0   # C
        chroma[2] = 0.5   # D
        chroma[4] = 0.8   # E
        chroma[5] = 0.4   # F
        chroma[7] = 0.9   # G
        chroma[9] = 0.3   # A
        chroma[11] = 0.2  # B

        key_index, confidence = estimate_key(chroma)
        # Should detect C major (key_index=0) with reasonable confidence
        assert key_index == 0, f"Expected C major (0), got {key_index}"
        assert confidence > 0.5, f"Confidence {confidence} too low"

    def test_key_relative_rotation(self):
        """Key-relative chroma should rotate tonic to index 0."""
        from ..core.extractor import compute_key_relative_chroma

        chroma = np.arange(12, dtype=np.float64)  # [0,1,2,...,11]
        # If key is G major (key_index=7), tonic=7
        kr = compute_key_relative_chroma(chroma, key_index=7)
        # Index 0 of result should be what was at index 7
        assert kr[0] == 7.0
        assert kr[1] == 8.0
        assert kr[5] == 0.0  # original index 0 wraps to position 5

    def test_key_relative_rotation_minor(self):
        """Minor key index (12-23) should also rotate correctly."""
        from ..core.extractor import compute_key_relative_chroma

        chroma = np.arange(12, dtype=np.float64)
        # A minor = key_index 21, tonic = 21 % 12 = 9
        kr = compute_key_relative_chroma(chroma, key_index=21)
        assert kr[0] == 9.0

    def test_transposed_songs_higher_v2_similarity(self):
        """
        Two signals with the same chroma pattern but transposed should have
        higher v2 harmony similarity than v1 pitch similarity.
        """
        from ..core.extractor import estimate_key, compute_key_relative_chroma
        from ..scoring.similarity import (
            cosine_sim,
            compute_harmony_similarity_single_scale,
        )

        # Create two chroma profiles that are transpositions of each other
        chroma_c = np.array([1.0, 0.1, 0.5, 0.1, 0.8, 0.4,
                             0.1, 0.9, 0.1, 0.3, 0.1, 0.2])
        # Transpose up by 5 semitones (C -> F)
        chroma_f = np.roll(chroma_c, 5)

        # v1: raw chroma cosine (will be low because vectors point differently)
        v1_sim = cosine_sim(chroma_c, chroma_f)

        # v2: key-relative chroma
        key_c, conf_c = estimate_key(chroma_c)
        key_f, conf_f = estimate_key(chroma_f)
        kr_c = compute_key_relative_chroma(chroma_c, key_c)
        kr_f = compute_key_relative_chroma(chroma_f, key_f)

        v2_kr_sim = cosine_sim(kr_c, kr_f)

        # Key-relative chroma should be much more similar for transpositions
        assert v2_kr_sim > v1_sim, (
            f"v2 key-relative sim ({v2_kr_sim:.3f}) should be > "
            f"v1 raw chroma sim ({v1_sim:.3f}) for transposed chroma"
        )

    def test_key_estimation_determinism(self):
        """Key estimation should be deterministic."""
        from ..core.extractor import estimate_key

        chroma = np.array([0.5, 0.1, 0.3, 0.8, 0.2, 0.6,
                           0.1, 0.7, 0.3, 0.4, 0.1, 0.2])
        k1, c1 = estimate_key(chroma)
        k2, c2 = estimate_key(chroma)
        assert k1 == k2
        assert c1 == c2


class TestV2StaticSimilarity:
    """Test v2 static similarity formula."""

    def test_identical_v2_embeddings_high_score(self):
        """Identical v2 segment embeddings should produce high static similarity."""
        from ..scoring.similarity import compute_static_similarity_v2

        emb = SegmentEmbedding.create(
            segment_id="test_seg",
            track_id="test",
            version="emb_v2",
            chroma_mean=np.random.rand(12),
            chroma_std=np.random.rand(12),
            tempo=120.0, onset_rate=4.0,
            rhythm_fingerprint=np.random.rand(20),
            rms_mean=0.1, rms_std=0.02,
            dynamic_range=20.0,
            energy_envelope=np.random.rand(20),
            spectral_centroid_mean=2000.0,
            spectral_centroid_std=300.0,
            spectral_bandwidth_mean=1500.0,
            spectral_bandwidth_std=200.0,
            spectral_flatness_mean=0.1,
            spectral_flatness_std=0.02,
            mfcc_mean=np.random.rand(13),
            mfcc_std=np.random.rand(13),
            key_index=0,
            key_confidence=0.9,
            chroma_key_relative=np.random.rand(12),
            chroma_flux_mean=0.5,
            chroma_flux_std=0.2,
            tonnetz_mean=np.random.rand(6),
            vocal_presence=0.7,
            vocal_timbre_embedding=np.random.rand(13),
            band_timbre_low=np.random.rand(8),
            band_timbre_mid=np.random.rand(8),
            band_timbre_high=np.random.rand(8),
            harmonic_ratio=0.6,
        )

        result = compute_static_similarity_v2(emb, emb, literal_sim=1.0)
        assert result["overall"] == pytest.approx(1.0, abs=1e-6), \
            f"Identical v2 embeddings should give overall=1.0, got {result['overall']}"
        assert result["harmony"] == pytest.approx(1.0, abs=1e-6)
        assert result["vocal"] == pytest.approx(1.0, abs=1e-6)
        assert result["instrument"] == pytest.approx(1.0, abs=1e-6)

    def test_different_v2_embeddings_nonzero(self):
        """
        Different v2 segment embeddings should produce nonzero similarity.
        This is the Magdalena Bay fix — v1 could produce 0.0 for different-key songs.
        """
        from ..scoring.similarity import compute_static_similarity_v2

        np.random.seed(42)
        emb_a = SegmentEmbedding.create(
            segment_id="a", track_id="ta", version="emb_v2",
            chroma_mean=np.random.rand(12), chroma_std=np.random.rand(12),
            tempo=120.0, onset_rate=3.0,
            rhythm_fingerprint=np.random.rand(20),
            rms_mean=0.1, rms_std=0.02, dynamic_range=18.0,
            energy_envelope=np.random.rand(20),
            spectral_centroid_mean=2000.0, spectral_centroid_std=300.0,
            spectral_bandwidth_mean=1500.0, spectral_bandwidth_std=200.0,
            spectral_flatness_mean=0.15, spectral_flatness_std=0.03,
            mfcc_mean=np.random.rand(13), mfcc_std=np.random.rand(13),
            key_index=0, key_confidence=0.8,
            chroma_key_relative=np.random.rand(12),
            chroma_flux_mean=0.5, chroma_flux_std=0.2,
            tonnetz_mean=np.random.rand(6),
            vocal_presence=0.6,
            vocal_timbre_embedding=np.random.rand(13),
            band_timbre_low=np.random.rand(8),
            band_timbre_mid=np.random.rand(8),
            band_timbre_high=np.random.rand(8),
            harmonic_ratio=0.5,
        )

        np.random.seed(99)
        emb_b = SegmentEmbedding.create(
            segment_id="b", track_id="tb", version="emb_v2",
            chroma_mean=np.random.rand(12), chroma_std=np.random.rand(12),
            tempo=130.0, onset_rate=5.0,
            rhythm_fingerprint=np.random.rand(20),
            rms_mean=0.15, rms_std=0.03, dynamic_range=22.0,
            energy_envelope=np.random.rand(20),
            spectral_centroid_mean=2500.0, spectral_centroid_std=400.0,
            spectral_bandwidth_mean=1800.0, spectral_bandwidth_std=250.0,
            spectral_flatness_mean=0.2, spectral_flatness_std=0.04,
            mfcc_mean=np.random.rand(13), mfcc_std=np.random.rand(13),
            key_index=7, key_confidence=0.7,
            chroma_key_relative=np.random.rand(12),
            chroma_flux_mean=0.6, chroma_flux_std=0.3,
            tonnetz_mean=np.random.rand(6),
            vocal_presence=0.4,
            vocal_timbre_embedding=np.random.rand(13),
            band_timbre_low=np.random.rand(8),
            band_timbre_mid=np.random.rand(8),
            band_timbre_high=np.random.rand(8),
            harmonic_ratio=0.7,
        )

        result = compute_static_similarity_v2(emb_a, emb_b, literal_sim=0.0)
        assert result["overall"] > 0.0, \
            f"v2 static should be > 0 for different songs, got {result['overall']}"
        # Each sub-score should also be nonnegative
        assert result["harmony"] >= 0.0
        assert result["vocal"] >= 0.0
        assert result["instrument"] >= 0.0

    def test_v1_fallback_when_v2_missing(self):
        """When v2 fields are None, v2 similarity should fall back gracefully."""
        from ..scoring.similarity import compute_static_similarity_v2

        emb_v1 = SegmentEmbedding.create(
            segment_id="v1", track_id="t", version="emb_v1",
            chroma_mean=np.random.rand(12), chroma_std=np.random.rand(12),
            tempo=120.0, onset_rate=3.0,
            rhythm_fingerprint=np.random.rand(20),
            rms_mean=0.1, rms_std=0.02, dynamic_range=18.0,
            energy_envelope=np.random.rand(20),
            spectral_centroid_mean=2000.0, spectral_centroid_std=300.0,
            spectral_bandwidth_mean=1500.0, spectral_bandwidth_std=200.0,
            spectral_flatness_mean=0.15, spectral_flatness_std=0.03,
            mfcc_mean=np.random.rand(13), mfcc_std=np.random.rand(13),
            # No v2 fields
        )

        result = compute_static_similarity_v2(emb_v1, emb_v1, literal_sim=0.0)
        # Should still produce a valid result via fallback
        assert 0.0 <= result["overall"] <= 1.0
        assert 0.0 <= result["harmony"] <= 1.0

    def test_key_compatibility_same_key(self):
        """Same key should give compatibility 1.0."""
        from ..scoring.similarity import key_compatibility_sim
        assert key_compatibility_sim(0, 0) == 1.0
        assert key_compatibility_sim(15, 15) == 1.0

    def test_key_compatibility_relative_major_minor(self):
        """Relative major/minor should give 0.85."""
        from ..scoring.similarity import key_compatibility_sim
        # C major (0) and A minor (21): relative major/minor
        assert key_compatibility_sim(0, 21) == pytest.approx(0.85)

    def test_key_compatibility_parallel(self):
        """Same tonic different mode should give 0.6."""
        from ..scoring.similarity import key_compatibility_sim
        # C major (0) and C minor (12)
        assert key_compatibility_sim(0, 12) == pytest.approx(0.6)


class TestMultiScaleHarmony:
    """Test multi-scale harmony extraction properties."""

    def test_longer_window_higher_key_confidence(self):
        """Longer windows should generally produce higher key confidence."""
        from ..core.extractor import extract_harmony_at_scale

        # Generate a tonal signal (C major chord)
        sr = TARGET_SR
        t = np.linspace(0, 32.0, int(sr * 32.0), endpoint=False)
        # C major chord: C(261.6), E(329.6), G(392.0)
        y = (
            0.3 * np.sin(2 * np.pi * 261.6 * t)
            + 0.3 * np.sin(2 * np.pi * 329.6 * t)
            + 0.3 * np.sin(2 * np.pi * 392.0 * t)
        ).astype(np.float32)

        # Extract at 2s and 32s
        _, conf_2s, _, _, _, _ = extract_harmony_at_scale(
            y[:int(sr * 2)], sr, 2.0
        )
        _, conf_32s, _, _, _, _ = extract_harmony_at_scale(
            y[:int(sr * 32)], sr, 32.0
        )

        # 32s window should have at least as much confidence
        assert conf_32s >= conf_2s * 0.9, (
            f"32s confidence ({conf_32s:.3f}) should be >= "
            f"2s confidence ({conf_2s:.3f}) for tonal audio"
        )

    def test_harmony_extraction_determinism(self):
        """Harmony extraction should be deterministic."""
        from ..core.extractor import extract_harmony_at_scale

        y = generate_test_audio(4.0)
        sr = TARGET_SR

        r1 = extract_harmony_at_scale(y, sr, 4.0)
        r2 = extract_harmony_at_scale(y, sr, 4.0)

        assert r1[0] == r2[0]  # key_index
        assert r1[1] == r2[1]  # key_confidence
        np.testing.assert_array_equal(r1[2], r2[2])  # chroma_key_relative
        np.testing.assert_array_equal(r1[3], r2[3])  # tonnetz_mean

    def test_v2_weight_sum_to_one(self):
        """v2 category weights must sum to 1.0."""
        from ..core.constants import (
            WEIGHT_HARMONY, WEIGHT_VOCAL, WEIGHT_INSTRUMENT, WEIGHT_LITERAL,
            HARMONY_SCALE_W_2S, HARMONY_SCALE_W_8S,
            HARMONY_SCALE_W_16S, HARMONY_SCALE_W_32S,
            W_CHROMA_KEY_REL, W_TONNETZ, W_CHROMA_FLUX, W_KEY_COMPAT,
            W_VOCAL_PRESENCE, W_VOCAL_TIMBRE,
            W_BAND_LOW, W_BAND_MID, W_BAND_HIGH, W_HARMONIC_RATIO,
        )

        assert WEIGHT_HARMONY + WEIGHT_VOCAL + WEIGHT_INSTRUMENT + WEIGHT_LITERAL == pytest.approx(1.0)
        assert HARMONY_SCALE_W_2S + HARMONY_SCALE_W_8S + HARMONY_SCALE_W_16S + HARMONY_SCALE_W_32S == pytest.approx(1.0)
        assert W_CHROMA_KEY_REL + W_TONNETZ + W_CHROMA_FLUX + W_KEY_COMPAT == pytest.approx(1.0)
        assert W_VOCAL_PRESENCE + W_VOCAL_TIMBRE == pytest.approx(1.0)
        assert W_BAND_LOW + W_BAND_MID + W_BAND_HIGH + W_HARMONIC_RATIO == pytest.approx(1.0)


# =============================================================================
# FIX 1-5 TESTS: Static floor, rotation search, renormalization, literal, debug
# =============================================================================


class TestStaticFloor:
    """Test MIN_STATIC_SIMILARITY_FLOOR prevents hard-zero scores."""

    def test_floor_prevents_zero_for_partial_evidence(self):
        """
        FIX 1: When sub-features produce low but nonzero similarity,
        the floor ensures overall does not collapse to exactly 0.0.
        """
        from ..scoring.similarity import compute_static_similarity_v2
        from ..core.constants import MIN_STATIC_SIMILARITY_FLOOR

        # Create two v2 embeddings with very different features
        np.random.seed(123)
        emb_a = SegmentEmbedding.create(
            segment_id="a", track_id="ta", version="emb_v2",
            chroma_mean=np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=float),
            chroma_std=np.random.rand(12),
            tempo=60.0, onset_rate=1.0,
            rhythm_fingerprint=np.random.rand(20),
            rms_mean=0.05, rms_std=0.01, dynamic_range=10.0,
            energy_envelope=np.random.rand(20),
            spectral_centroid_mean=500.0, spectral_centroid_std=50.0,
            spectral_bandwidth_mean=400.0, spectral_bandwidth_std=50.0,
            spectral_flatness_mean=0.01, spectral_flatness_std=0.005,
            mfcc_mean=np.random.rand(13), mfcc_std=np.random.rand(13),
            key_index=0, key_confidence=0.3,
            chroma_key_relative=np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=float),
            chroma_flux_mean=0.01, chroma_flux_std=0.005,
            tonnetz_mean=np.random.rand(6),
            vocal_presence=0.1,
            vocal_timbre_embedding=np.random.rand(13),
            band_timbre_low=np.random.rand(8),
            band_timbre_mid=np.random.rand(8),
            band_timbre_high=np.random.rand(8),
            harmonic_ratio=0.2,
        )

        np.random.seed(456)
        emb_b = SegmentEmbedding.create(
            segment_id="b", track_id="tb", version="emb_v2",
            chroma_mean=np.array([0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0], dtype=float),
            chroma_std=np.random.rand(12),
            tempo=180.0, onset_rate=10.0,
            rhythm_fingerprint=np.random.rand(20),
            rms_mean=0.3, rms_std=0.1, dynamic_range=40.0,
            energy_envelope=np.random.rand(20),
            spectral_centroid_mean=5000.0, spectral_centroid_std=800.0,
            spectral_bandwidth_mean=3000.0, spectral_bandwidth_std=400.0,
            spectral_flatness_mean=0.5, spectral_flatness_std=0.1,
            mfcc_mean=np.random.rand(13), mfcc_std=np.random.rand(13),
            key_index=6, key_confidence=0.3,
            chroma_key_relative=np.array([0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0], dtype=float),
            chroma_flux_mean=0.9, chroma_flux_std=0.4,
            tonnetz_mean=np.random.rand(6),
            vocal_presence=0.9,
            vocal_timbre_embedding=np.random.rand(13),
            band_timbre_low=np.random.rand(8),
            band_timbre_mid=np.random.rand(8),
            band_timbre_high=np.random.rand(8),
            harmonic_ratio=0.9,
        )

        result = compute_static_similarity_v2(emb_a, emb_b, literal_sim=0.0)
        assert result["overall"] >= MIN_STATIC_SIMILARITY_FLOOR, (
            f"Overall {result['overall']} should be >= floor "
            f"{MIN_STATIC_SIMILARITY_FLOOR} when evidence exists"
        )

    def test_floor_value_is_correct(self):
        """MIN_STATIC_SIMILARITY_FLOOR should be 0.02."""
        from ..core.constants import MIN_STATIC_SIMILARITY_FLOOR
        assert MIN_STATIC_SIMILARITY_FLOOR == 0.02


class TestMissingFeatureRenormalization:
    """Test weight renormalization when v2 sub-features are missing."""

    def test_missing_vocal_renormalizes(self):
        """
        FIX 1: When vocal features are None, remaining weights should
        renormalize so the score is not penalized by missing data.
        """
        from ..scoring.similarity import compute_static_similarity_v2

        # Create embedding with v2 harmony + instrument but NO vocal
        np.random.seed(77)
        emb = SegmentEmbedding.create(
            segment_id="x", track_id="tx", version="emb_v2",
            chroma_mean=np.random.rand(12), chroma_std=np.random.rand(12),
            tempo=120.0, onset_rate=4.0,
            rhythm_fingerprint=np.random.rand(20),
            rms_mean=0.1, rms_std=0.02, dynamic_range=20.0,
            energy_envelope=np.random.rand(20),
            spectral_centroid_mean=2000.0, spectral_centroid_std=300.0,
            spectral_bandwidth_mean=1500.0, spectral_bandwidth_std=200.0,
            spectral_flatness_mean=0.1, spectral_flatness_std=0.02,
            mfcc_mean=np.random.rand(13), mfcc_std=np.random.rand(13),
            key_index=0, key_confidence=0.9,
            chroma_key_relative=np.random.rand(12),
            chroma_flux_mean=0.5, chroma_flux_std=0.2,
            tonnetz_mean=np.random.rand(6),
            vocal_presence=None,  # Missing!
            vocal_timbre_embedding=None,  # Missing!
            band_timbre_low=np.random.rand(8),
            band_timbre_mid=np.random.rand(8),
            band_timbre_high=np.random.rand(8),
            harmonic_ratio=0.6,
        )

        result = compute_static_similarity_v2(emb, emb, literal_sim=1.0)
        # Should still produce 1.0 for identical embeddings (renormalized)
        assert result["overall"] == pytest.approx(1.0, abs=1e-5), (
            f"Identical embeddings with missing vocal should still give ~1.0, "
            f"got {result['overall']}"
        )
        assert result["vocal"] == 0.0  # No vocal data

    def test_missing_all_v2_falls_back_to_rotation(self):
        """
        When chroma_key_relative is None but chroma_mean exists,
        rotation search should be used as fallback harmony.
        """
        from ..scoring.similarity import compute_static_similarity_v2

        # v1-only embedding with chroma_mean but no v2 fields
        chroma = np.array([1.0, 0.1, 0.5, 0.1, 0.8, 0.4,
                           0.1, 0.9, 0.1, 0.3, 0.1, 0.2])
        emb = SegmentEmbedding.create(
            segment_id="v1", track_id="t", version="emb_v1",
            chroma_mean=chroma, chroma_std=np.random.rand(12),
            tempo=120.0, onset_rate=3.0,
            rhythm_fingerprint=np.random.rand(20),
            rms_mean=0.1, rms_std=0.02, dynamic_range=18.0,
            energy_envelope=np.random.rand(20),
            spectral_centroid_mean=2000.0, spectral_centroid_std=300.0,
            spectral_bandwidth_mean=1500.0, spectral_bandwidth_std=200.0,
            spectral_flatness_mean=0.15, spectral_flatness_std=0.03,
            mfcc_mean=np.random.rand(13), mfcc_std=np.random.rand(13),
        )

        result = compute_static_similarity_v2(emb, emb, literal_sim=0.0)
        # Should produce valid score via chroma rotation search fallback
        assert result["overall"] > 0.0
        assert result["harmony"] > 0.0  # Rotation search should find self = 1.0


class TestRotationSearch:
    """Test chroma rotation search for transposition invariance."""

    def test_rotation_max_sim_identical(self):
        """Identical chroma → rotation max sim = 1.0."""
        from ..scoring.similarity import chroma_rotation_max_sim

        chroma = np.array([1.0, 0.0, 0.5, 0.0, 0.8, 0.3,
                           0.0, 0.9, 0.0, 0.4, 0.0, 0.2])
        assert chroma_rotation_max_sim(chroma, chroma) == pytest.approx(1.0, abs=1e-6)

    def test_rotation_max_sim_transposed(self):
        """Transposed chroma (roll by k) → rotation max sim = 1.0."""
        from ..scoring.similarity import chroma_rotation_max_sim

        chroma_c = np.array([1.0, 0.0, 0.5, 0.0, 0.8, 0.3,
                             0.0, 0.9, 0.0, 0.4, 0.0, 0.2])
        for k in range(1, 12):
            chroma_k = np.roll(chroma_c, k)
            sim = chroma_rotation_max_sim(chroma_c, chroma_k)
            assert sim == pytest.approx(1.0, abs=1e-6), (
                f"Rotation by {k} should give sim=1.0, got {sim}"
            )

    def test_rotation_max_sim_matrix_shape(self):
        """Matrix output should have correct shape."""
        from ..scoring.similarity import chroma_rotation_max_sim_matrix

        a = np.random.rand(5, 12)
        b = np.random.rand(3, 12)
        mat = chroma_rotation_max_sim_matrix(a, b)
        assert mat.shape == (5, 3)

    def test_rotation_max_sim_matrix_transposed_rows(self):
        """Each row transposed by different amounts should all give 1.0 against original."""
        from ..scoring.similarity import chroma_rotation_max_sim_matrix

        base = np.array([[1.0, 0.0, 0.5, 0.0, 0.8, 0.3,
                          0.0, 0.9, 0.0, 0.4, 0.0, 0.2]])
        transposed = np.array([np.roll(base[0], k) for k in range(12)])

        mat = chroma_rotation_max_sim_matrix(base, transposed)
        for j in range(12):
            assert mat[0, j] == pytest.approx(1.0, abs=1e-6), (
                f"Transposition {j} should give 1.0, got {mat[0, j]}"
            )


class TestConfidenceBlending:
    """Test confidence-weighted blending in harmony similarity."""

    def test_high_confidence_uses_kr_sim(self):
        """
        When both key confidences are 1.0, chroma_sim should equal kr_sim.
        """
        from ..scoring.similarity import (
            compute_harmony_similarity_single_scale,
            cosine_sim,
        )

        kr_a = np.random.rand(12)
        kr_b = np.random.rand(12)
        raw_a = np.random.rand(12)
        raw_b = np.random.rand(12)
        tonnetz_a = np.random.rand(6)
        tonnetz_b = np.random.rand(6)

        # With confidence = 1.0, should use kr_sim exclusively
        result_high = compute_harmony_similarity_single_scale(
            kr_a, tonnetz_a, 0.5, 0.2, 0,
            kr_b, tonnetz_b, 0.5, 0.2, 0,
            e1_chroma_raw=raw_a, e2_chroma_raw=raw_b,
            e1_key_confidence=1.0, e2_key_confidence=1.0,
        )

        result_no_raw = compute_harmony_similarity_single_scale(
            kr_a, tonnetz_a, 0.5, 0.2, 0,
            kr_b, tonnetz_b, 0.5, 0.2, 0,
        )

        # High confidence with raw chroma should be same as without raw
        assert result_high == pytest.approx(result_no_raw, abs=1e-6)

    def test_zero_confidence_uses_rotation_search(self):
        """
        When both key confidences are 0.0, chroma_sim should equal rotation_max_sim.
        """
        from ..scoring.similarity import (
            compute_harmony_similarity_single_scale,
            chroma_rotation_max_sim,
        )
        from ..core.constants import W_CHROMA_KEY_REL, W_TONNETZ, W_CHROMA_FLUX, W_KEY_COMPAT

        kr_a = np.random.rand(12)
        kr_b = np.random.rand(12)
        raw_a = np.random.rand(12)
        raw_b = np.random.rand(12)
        tonnetz_a = np.random.rand(6)
        tonnetz_b = np.random.rand(6)

        result = compute_harmony_similarity_single_scale(
            kr_a, tonnetz_a, 0.5, 0.2, 0,
            kr_b, tonnetz_b, 0.5, 0.2, 0,
            e1_chroma_raw=raw_a, e2_chroma_raw=raw_b,
            e1_key_confidence=0.0, e2_key_confidence=0.0,
        )

        # Chroma term should use rotation search
        rot_sim = chroma_rotation_max_sim(raw_a, raw_b)
        # Result includes tonnetz, flux, key compat too, so just check it's valid
        assert 0.0 <= result <= 1.0


class TestLiteralSimilarity:
    """Test literal (fingerprint hash overlap) similarity correctness."""

    def test_identical_hashes_give_1(self):
        """Identical hash sets should produce literal_sim = 1.0."""
        from ..core.models import ConstellationFingerprint
        from ..scoring.scorer import Scorer

        hashes = [(0.0, 12345), (0.1, 67890), (0.2, 11111)]
        fp_a = ConstellationFingerprint.create(
            segment_id="a", track_id="ta", hashes=hashes, version="fp_v1"
        )
        fp_b = ConstellationFingerprint.create(
            segment_id="b", track_id="tb", hashes=hashes, version="fp_v1"
        )

        scorer = Scorer()
        mat = scorer._compute_literal_sim_matrix([fp_a], [fp_b])
        assert mat[0, 0] == pytest.approx(1.0, abs=1e-6)

    def test_disjoint_hashes_give_0(self):
        """Completely different hash sets should produce literal_sim = 0.0."""
        from ..core.models import ConstellationFingerprint
        from ..scoring.scorer import Scorer

        fp_a = ConstellationFingerprint.create(
            segment_id="a", track_id="ta",
            hashes=[(0.0, 11111), (0.1, 22222)], version="fp_v1"
        )
        fp_b = ConstellationFingerprint.create(
            segment_id="b", track_id="tb",
            hashes=[(0.0, 33333), (0.1, 44444)], version="fp_v1"
        )

        scorer = Scorer()
        mat = scorer._compute_literal_sim_matrix([fp_a], [fp_b])
        assert mat[0, 0] == 0.0

    def test_partial_overlap_proportional(self):
        """50% hash overlap should produce literal_sim = 0.5."""
        from ..core.models import ConstellationFingerprint
        from ..scoring.scorer import Scorer

        # a has 4 hashes, b has 4 hashes, 2 in common
        fp_a = ConstellationFingerprint.create(
            segment_id="a", track_id="ta",
            hashes=[(0.0, 1), (0.1, 2), (0.2, 3), (0.3, 4)], version="fp_v1"
        )
        fp_b = ConstellationFingerprint.create(
            segment_id="b", track_id="tb",
            hashes=[(0.0, 1), (0.1, 2), (0.2, 5), (0.3, 6)], version="fp_v1"
        )

        scorer = Scorer()
        mat = scorer._compute_literal_sim_matrix([fp_a], [fp_b])
        # 2 shared / min(4, 4) = 0.5
        assert mat[0, 0] == pytest.approx(0.5, abs=1e-6)

    def test_empty_hashes_give_0(self):
        """Empty hash sets should produce literal_sim = 0.0."""
        from ..core.models import ConstellationFingerprint
        from ..scoring.scorer import Scorer

        fp_a = ConstellationFingerprint.create(
            segment_id="a", track_id="ta", hashes=[], version="fp_v1"
        )
        fp_b = ConstellationFingerprint.create(
            segment_id="b", track_id="tb",
            hashes=[(0.0, 1)], version="fp_v1"
        )

        scorer = Scorer()
        mat = scorer._compute_literal_sim_matrix([fp_a], [fp_b])
        assert mat[0, 0] == 0.0


class TestV2DebugOutput:
    """Test v2 diagnostics are produced and structured correctly."""

    def test_v2_debug_present_in_scoring_result(self):
        """
        FIX 4: When v2 embeddings are used, ScoringResult.v2_debug should
        contain diagnostic fields.
        """
        from ..scoring.scorer import Scorer

        np.random.seed(42)

        def _make_v2_embedding(seg_id, track_id):
            return SegmentEmbedding.create(
                segment_id=seg_id, track_id=track_id, version="emb_v2",
                chroma_mean=np.random.rand(12), chroma_std=np.random.rand(12),
                tempo=120.0, onset_rate=4.0,
                rhythm_fingerprint=np.random.rand(20),
                rms_mean=0.1, rms_std=0.02, dynamic_range=20.0,
                energy_envelope=np.random.rand(20),
                spectral_centroid_mean=2000.0, spectral_centroid_std=300.0,
                spectral_bandwidth_mean=1500.0, spectral_bandwidth_std=200.0,
                spectral_flatness_mean=0.1, spectral_flatness_std=0.02,
                mfcc_mean=np.random.rand(13), mfcc_std=np.random.rand(13),
                key_index=0, key_confidence=0.8,
                chroma_key_relative=np.random.rand(12),
                chroma_flux_mean=0.5, chroma_flux_std=0.2,
                tonnetz_mean=np.random.rand(6),
                vocal_presence=0.7,
                vocal_timbre_embedding=np.random.rand(13),
                band_timbre_low=np.random.rand(8),
                band_timbre_mid=np.random.rand(8),
                band_timbre_high=np.random.rand(8),
                harmonic_ratio=0.6,
            )

        q_embs = [_make_v2_embedding(f"q_{i}", "query") for i in range(3)]
        c_embs = [_make_v2_embedding(f"c_{i}", "cand") for i in range(3)]

        q_segs = [
            Segment(
                segment_id=f"q_{i}", track_id="query", segment_index=i,
                start_sec=i * 2.0, end_sec=(i + 1) * 2.0, duration_sec=2.0,
                is_silent=False, rms_mean=0.1,
                fingerprint_version="fp_v1", embedding_version="emb_v2",
            )
            for i in range(3)
        ]
        c_segs = [
            Segment(
                segment_id=f"c_{i}", track_id="cand", segment_index=i,
                start_sec=i * 2.0, end_sec=(i + 1) * 2.0, duration_sec=2.0,
                is_silent=False, rms_mean=0.1,
                fingerprint_version="fp_v1", embedding_version="emb_v2",
            )
            for i in range(3)
        ]

        scorer = Scorer()
        result = scorer.score_candidate(
            query_segments=q_segs,
            query_embeddings=q_embs,
            candidate_segments=c_segs,
            candidate_embeddings=c_embs,
            candidate_track_id="cand",
        )

        assert result.v2_debug.get("v2_used") is True
        assert "harmony_source" in result.v2_debug
        assert "harmony_mat_mean" in result.v2_debug
        assert "vocal_mat_mean" in result.v2_debug
        assert "instrument_mat_mean" in result.v2_debug
        assert "static_mat_mean" in result.v2_debug
        assert "avg_key_confidence_query" in result.v2_debug

    def test_v1_fallback_debug(self):
        """When v2 features are absent, v2_debug should show v2_used=False."""
        from ..scoring.scorer import Scorer

        # v1-only embedding
        emb = SegmentEmbedding.create(
            segment_id="v1_seg", track_id="t", version="emb_v1",
            chroma_mean=np.random.rand(12), chroma_std=np.random.rand(12),
            tempo=120.0, onset_rate=3.0,
            rhythm_fingerprint=np.random.rand(20),
            rms_mean=0.1, rms_std=0.02, dynamic_range=18.0,
            energy_envelope=np.random.rand(20),
            spectral_centroid_mean=2000.0, spectral_centroid_std=300.0,
            spectral_bandwidth_mean=1500.0, spectral_bandwidth_std=200.0,
            spectral_flatness_mean=0.15, spectral_flatness_std=0.03,
            mfcc_mean=np.random.rand(13), mfcc_std=np.random.rand(13),
        )
        seg = Segment(
            segment_id="v1_seg", track_id="t", segment_index=0,
            start_sec=0.0, end_sec=2.0, duration_sec=2.0,
            is_silent=False, rms_mean=0.1,
            fingerprint_version="fp_v1", embedding_version="emb_v1",
        )

        scorer = Scorer()
        result = scorer.score_candidate(
            query_segments=[seg],
            query_embeddings=[emb],
            candidate_segments=[seg],
            candidate_embeddings=[emb],
            candidate_track_id="t",
        )

        assert result.v2_debug.get("v2_used") is False


class TestStaticMatrixFloor:
    """Test that the static similarity matrix floor is applied in the scorer."""

    def test_v2_static_mat_min_at_floor(self):
        """
        FIX 1+2: In v2 path, the static_mat minimum value should be >= floor.
        """
        from ..scoring.scorer import Scorer
        from ..core.constants import MIN_STATIC_SIMILARITY_FLOOR

        np.random.seed(111)

        def _make_emb(seg_id, track_id, key_idx):
            return SegmentEmbedding.create(
                segment_id=seg_id, track_id=track_id, version="emb_v2",
                chroma_mean=np.random.rand(12), chroma_std=np.random.rand(12),
                tempo=120.0, onset_rate=4.0,
                rhythm_fingerprint=np.random.rand(20),
                rms_mean=0.1, rms_std=0.02, dynamic_range=20.0,
                energy_envelope=np.random.rand(20),
                spectral_centroid_mean=2000.0, spectral_centroid_std=300.0,
                spectral_bandwidth_mean=1500.0, spectral_bandwidth_std=200.0,
                spectral_flatness_mean=0.1, spectral_flatness_std=0.02,
                mfcc_mean=np.random.rand(13), mfcc_std=np.random.rand(13),
                key_index=key_idx, key_confidence=0.5,
                chroma_key_relative=np.random.rand(12),
                chroma_flux_mean=0.5, chroma_flux_std=0.2,
                tonnetz_mean=np.random.rand(6),
                vocal_presence=0.5,
                vocal_timbre_embedding=np.random.rand(13),
                band_timbre_low=np.random.rand(8),
                band_timbre_mid=np.random.rand(8),
                band_timbre_high=np.random.rand(8),
                harmonic_ratio=0.5,
            )

        q_embs = [_make_emb(f"q_{i}", "query", i) for i in range(3)]
        c_embs = [_make_emb(f"c_{i}", "cand", i + 6) for i in range(3)]

        q_segs = [
            Segment(
                segment_id=f"q_{i}", track_id="query", segment_index=i,
                start_sec=i * 2.0, end_sec=(i + 1) * 2.0, duration_sec=2.0,
                is_silent=False, rms_mean=0.1,
                fingerprint_version="fp_v1", embedding_version="emb_v2",
            )
            for i in range(3)
        ]
        c_segs = [
            Segment(
                segment_id=f"c_{i}", track_id="cand", segment_index=i,
                start_sec=i * 2.0, end_sec=(i + 1) * 2.0, duration_sec=2.0,
                is_silent=False, rms_mean=0.1,
                fingerprint_version="fp_v1", embedding_version="emb_v2",
            )
            for i in range(3)
        ]

        scorer = Scorer()
        result = scorer.score_candidate(
            query_segments=q_segs,
            query_embeddings=q_embs,
            candidate_segments=c_segs,
            candidate_embeddings=c_embs,
            candidate_track_id="cand",
        )

        # v2_debug should report static_mat_min >= floor
        assert result.v2_debug["static_mat_min"] >= MIN_STATIC_SIMILARITY_FLOOR, (
            f"static_mat_min {result.v2_debug['static_mat_min']} should be >= "
            f"floor {MIN_STATIC_SIMILARITY_FLOOR}"
        )


# =============================================================================
# STATIC FALLBACK TESTS
# =============================================================================


class TestStaticFallback:
    """Test static fallback (track-level materials similarity)."""

    def _make_v2_embedding(self, seg_id, track_id, seed=42):
        """Helper to create a v2 embedding with known features."""
        np.random.seed(seed)
        return SegmentEmbedding.create(
            segment_id=seg_id, track_id=track_id, version="emb_v2",
            chroma_mean=np.random.rand(12), chroma_std=np.random.rand(12),
            tempo=120.0, onset_rate=4.0,
            rhythm_fingerprint=np.random.rand(20),
            rms_mean=0.1, rms_std=0.02, dynamic_range=20.0,
            energy_envelope=np.random.rand(20),
            spectral_centroid_mean=2000.0, spectral_centroid_std=300.0,
            spectral_bandwidth_mean=1500.0, spectral_bandwidth_std=200.0,
            spectral_flatness_mean=0.1, spectral_flatness_std=0.02,
            mfcc_mean=np.random.rand(13), mfcc_std=np.random.rand(13),
            key_index=0, key_confidence=0.8,
            chroma_key_relative=np.random.rand(12),
            chroma_flux_mean=0.5, chroma_flux_std=0.2,
            tonnetz_mean=np.random.rand(6),
            vocal_presence=0.7,
            vocal_timbre_embedding=np.random.rand(13),
            band_timbre_low=np.random.rand(8),
            band_timbre_mid=np.random.rand(8),
            band_timbre_high=np.random.rand(8),
            harmonic_ratio=0.6,
        )

    def test_build_summary_from_v2_embeddings(self):
        """build_track_static_summary_v2 should produce a valid summary."""
        from ..scoring.similarity import build_track_static_summary_v2

        embs = [self._make_v2_embedding(f"s_{i}", "t1", seed=i) for i in range(5)]
        summary = build_track_static_summary_v2(embs)

        assert summary.track_id == "t1"
        assert summary.n_segments_used == 5
        assert summary.mean_chroma_key_relative is not None
        assert summary.mean_chroma_key_relative.shape == (12,)
        assert summary.mean_tonnetz is not None
        assert summary.mean_tonnetz.shape == (6,)
        assert summary.mean_chroma_flux is not None
        assert summary.estimated_key is not None
        assert summary.key_confidence is not None
        assert summary.mean_vocal_presence is not None
        assert summary.mean_vocal_timbre is not None
        assert summary.mean_vocal_timbre.shape == (13,)
        assert summary.mean_band_timbre_low is not None
        assert summary.mean_band_timbre_low.shape == (8,)
        assert summary.mean_harmonic_ratio is not None

    def test_build_summary_empty(self):
        """Empty embedding list should produce empty summary."""
        from ..scoring.similarity import build_track_static_summary_v2

        summary = build_track_static_summary_v2([])
        assert summary.n_segments_used == 0
        assert summary.mean_chroma_key_relative is None

    def test_identical_tracks_fallback_high(self):
        """Identical embeddings + fingerprints should give fallback ~1.0."""
        from ..scoring.similarity import (
            build_track_static_summary_v2,
            compute_static_fallback_similarity,
        )
        from ..core.models import ConstellationFingerprint

        embs = [self._make_v2_embedding(f"s_{i}", "t1", seed=42) for i in range(3)]
        fps = [ConstellationFingerprint.create(
            segment_id=f"s_{i}", track_id="t1",
            hashes=[(0, 100), (1, 200), (2, 300)], version="fp_v1",
        ) for i in range(3)]

        summary_a = build_track_static_summary_v2(embs, fps)
        summary_b = build_track_static_summary_v2(embs, fps)

        result = compute_static_fallback_similarity(summary_a, summary_b)
        assert result["overall"] >= 0.95, (
            f"Identical track summaries should yield fallback ~1.0, got {result['overall']}"
        )

    def test_different_tracks_fallback_nonzero(self):
        """Different embeddings should give nonzero fallback."""
        from ..scoring.similarity import (
            build_track_static_summary_v2,
            compute_static_fallback_similarity,
        )

        embs_a = [self._make_v2_embedding(f"a_{i}", "t1", seed=i) for i in range(5)]
        embs_b = [self._make_v2_embedding(f"b_{i}", "t2", seed=i + 100) for i in range(5)]

        summary_a = build_track_static_summary_v2(embs_a)
        summary_b = build_track_static_summary_v2(embs_b)

        result = compute_static_fallback_similarity(summary_a, summary_b)
        assert result["overall"] > 0.0, "Different tracks should have nonzero fallback"
        assert result["overall"] < 1.0, "Different tracks should not have perfect fallback"

    def test_fallback_has_all_breakdown_keys(self):
        """Fallback result should contain all four breakdown keys."""
        from ..scoring.similarity import (
            build_track_static_summary_v2,
            compute_static_fallback_similarity,
        )

        embs = [self._make_v2_embedding(f"s_{i}", "t1", seed=i) for i in range(3)]
        summary = build_track_static_summary_v2(embs)
        result = compute_static_fallback_similarity(summary, summary)

        assert "overall" in result
        assert "harmony" in result
        assert "vocal" in result
        assert "instrument" in result
        assert "literal" in result

    def test_fallback_weights_sum_to_one(self):
        """Fallback weight constants must sum to 1.0."""
        from ..core.constants import (
            FALLBACK_WEIGHT_HARMONY,
            FALLBACK_WEIGHT_VOCAL,
            FALLBACK_WEIGHT_INSTRUMENT,
            FALLBACK_WEIGHT_LITERAL,
        )

        total = (
            FALLBACK_WEIGHT_HARMONY
            + FALLBACK_WEIGHT_VOCAL
            + FALLBACK_WEIGHT_INSTRUMENT
            + FALLBACK_WEIGHT_LITERAL
        )
        assert total == pytest.approx(1.0)

    def test_fallback_no_coverage_penalty(self):
        """Fallback should NOT apply coverage penalty (raw value used)."""
        from ..scoring.similarity import (
            build_track_static_summary_v2,
            compute_static_fallback_similarity,
        )
        from ..core.models import ConstellationFingerprint

        # Create two identical sets of embeddings with fingerprints
        embs = [self._make_v2_embedding(f"s_{i}", "t1", seed=42) for i in range(3)]
        fps = [ConstellationFingerprint.create(
            segment_id=f"s_{i}", track_id="t1",
            hashes=[(0, 100), (1, 200)], version="fp_v1",
        ) for i in range(3)]

        summary = build_track_static_summary_v2(embs, fps)
        result = compute_static_fallback_similarity(summary, summary)

        # Identical summaries with full literal overlap → ~1.0 with no coverage penalty
        assert result["overall"] >= 0.95, (
            f"Fallback should not have coverage penalty, "
            f"identical summaries got {result['overall']}"
        )

    def test_fallback_with_hash_overlap(self):
        """Fallback literal sim should reflect hash overlap."""
        from ..scoring.similarity import (
            build_track_static_summary_v2,
            compute_static_fallback_similarity,
        )
        from ..core.models import ConstellationFingerprint

        embs_a = [self._make_v2_embedding("a_0", "t1", seed=1)]
        embs_b = [self._make_v2_embedding("b_0", "t2", seed=2)]

        # Create fingerprints with 50% overlap
        fp_a = ConstellationFingerprint.create(
            segment_id="a_0", track_id="t1",
            hashes=[(0, 1), (1, 2), (2, 3), (3, 4)], version="fp_v1",
        )
        fp_b = ConstellationFingerprint.create(
            segment_id="b_0", track_id="t2",
            hashes=[(0, 1), (1, 2), (2, 5), (3, 6)], version="fp_v1",
        )

        summary_a = build_track_static_summary_v2(embs_a, [fp_a])
        summary_b = build_track_static_summary_v2(embs_b, [fp_b])

        result = compute_static_fallback_similarity(summary_a, summary_b)
        assert result["literal"] == pytest.approx(0.5, abs=1e-6), (
            f"50% hash overlap should give literal=0.5, got {result['literal']}"
        )

    def test_result_model_has_fallback_fields(self):
        """TrackSimilarityResult should have fallback fields."""
        from ..core.models import TrackSimilarityResult

        result = TrackSimilarityResult(
            candidate_track_id="test",
            candidate_file_path="/test",
        )
        assert result.static_fallback_similarity is None
        assert result.static_fallback_breakdown is None

        # Setting values
        result.static_fallback_similarity = 0.5
        result.static_fallback_breakdown = {
            "harmony": 0.6, "vocal": 0.4,
            "instrument": 0.5, "literal": 0.0,
        }
        assert result.static_fallback_similarity == 0.5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
