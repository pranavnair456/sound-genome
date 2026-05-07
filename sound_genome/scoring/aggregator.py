"""
Aggregator: Segment matches → Song-level similarity.

Combines segment match evidence into track-level similarity scores
with interpretable metrics like coverage, dominant lane, etc.

Updated for three-view similarity (static, dynamic, combined) with
separate structural and vibe match sets.
"""

from dataclasses import dataclass
from typing import List, Dict, Any

from ..core.models import (
    Track,
    MergedMatch,
    TrackSimilarityResult,
)
from ..core.constants import DEFAULT_STATIC_WEIGHT_ALPHA
from .scorer import ScoringResult
from .similarity import compute_combined_similarity


class Aggregator:
    """
    Aggregates segment matches into song-level similarity.

    Computes:
    - Three-view song-level similarity (static, dynamic, combined)
    - Per-category breakdowns (static and dynamic)
    - Coverage metrics
    - Dominant lane analysis
    - Separate structural and vibe match aggregation
    """

    def __init__(self, alpha: float = DEFAULT_STATIC_WEIGHT_ALPHA):
        """
        Initialize aggregator.

        Args:
            alpha: Weight for static similarity in combined score (default 0.5)
        """
        self._alpha = alpha

    def aggregate(
        self,
        query_duration_sec: float,
        candidate_track: Track,
        scoring_result: ScoringResult,
    ) -> TrackSimilarityResult:
        """
        Aggregate segment matches into song-level similarity.

        Args:
            query_duration_sec: Duration of query track
            candidate_track: Candidate track metadata
            scoring_result: Result from Level 2 scoring

        Returns:
            TrackSimilarityResult with three-view song-level scores and evidence
        """
        merged_matches = scoring_result.merged_matches
        structural_matches = scoring_result.structural_matches
        vibe_matches = scoring_result.vibe_matches

        if not merged_matches and not structural_matches and not vibe_matches:
            return self._empty_result(
                candidate_track, scoring_result,
                "no matches",
            )

        # =================================================================
        # STATIC track-level similarity: from structural_matches ONLY
        # =================================================================
        if structural_matches:
            structural_total_weight = sum(m.duration_sec for m in structural_matches)
            static_sim = sum(
                (m.static_similarity if m.static_similarity is not None
                 else m.similarity.get("overall", 0.0)) * m.duration_sec
                for m in structural_matches
            ) / max(structural_total_weight, 1e-10)

            # Legacy per-category breakdown from structural_matches
            def _structural_weighted_avg(key: str) -> float:
                vals = [m.similarity.get(key, 0.0) * m.duration_sec
                        for m in structural_matches]
                return sum(vals) / max(structural_total_weight, 1e-10)

            pitch_sim = _structural_weighted_avg("pitch")
            time_sim = _structural_weighted_avg("time")
            loudness_sim = _structural_weighted_avg("loudness")
            timbre_sim = _structural_weighted_avg("timbre")
        else:
            static_sim = 0.0
            pitch_sim = 0.0
            time_sim = 0.0
            loudness_sim = 0.0
            timbre_sim = 0.0

        # =================================================================
        # DYNAMIC track-level similarity: from vibe_matches ONLY
        # =================================================================
        if vibe_matches:
            vibe_total_weight = sum(m.duration_sec for m in vibe_matches)
            dynamic_sim = sum(
                (m.dynamic_similarity if m.dynamic_similarity is not None
                 else m.similarity.get("overall", 0.0)) * m.duration_sec
                for m in vibe_matches
            ) / max(vibe_total_weight, 1e-10)
        else:
            dynamic_sim = None

        # =================================================================
        # COMBINED: compute_combined_similarity(static, dynamic, alpha)
        # =================================================================
        if dynamic_sim is not None and static_sim > 0.0:
            combined_sim = compute_combined_similarity(
                static_sim, dynamic_sim, self._alpha
            )
        else:
            combined_sim = static_sim

        # =================================================================
        # Coverage and dominant lane: from merged_matches
        # =================================================================
        if merged_matches:
            total_query_duration = sum(
                m.query_end_sec - m.query_start_sec for m in merged_matches
            )
            total_cand_duration = sum(
                m.candidate_end_sec - m.candidate_start_sec for m in merged_matches
            )
            total_matched_duration = (total_query_duration + total_cand_duration) / 2.0

            query_coverage = min(1.0, total_query_duration / max(query_duration_sec, 1e-10))
            candidate_coverage = min(1.0, total_cand_duration / max(candidate_track.duration_sec, 1e-10))

            lane_durations: Dict[int, float] = {}
            for m in merged_matches:
                lane_durations[m.lane_id] = lane_durations.get(m.lane_id, 0) + m.duration_sec

            dominant_lane = max(lane_durations.keys(), key=lambda k: lane_durations[k])
            dominant_lane_offset = sum(
                m.offset_sec * m.duration_sec
                for m in merged_matches if m.lane_id == dominant_lane
            ) / max(sum(m.duration_sec for m in merged_matches if m.lane_id == dominant_lane), 1e-10)
        else:
            total_matched_duration = 0.0
            query_coverage = 0.0
            candidate_coverage = 0.0
            lane_durations = {}
            dominant_lane = 0
            dominant_lane_offset = 0.0

        # Apply coverage penalty for partial matches
        coverage_factor = min(query_coverage, candidate_coverage)
        adjusted_static = static_sim * (0.5 + 0.5 * coverage_factor) if static_sim else 0.0
        adjusted_dynamic = dynamic_sim * (0.5 + 0.5 * coverage_factor) if dynamic_sim is not None else None
        adjusted_combined = combined_sim * (0.5 + 0.5 * coverage_factor) if combined_sim else adjusted_static

        # Aggregate structural matches
        structural_stats = self._aggregate_match_set(structural_matches, "structural")

        # Aggregate vibe matches
        vibe_stats = self._aggregate_match_set(vibe_matches, "vibe")

        # =================================================================
        # Aligned v2 breakdown from structural matches
        # In v2 path: pitch→harmony, timbre→instrument
        # =================================================================
        v2_debug = scoring_result.v2_debug or {}
        v2_used = v2_debug.get("v2_used", False)

        if v2_used and structural_matches:
            harmony_sim_aligned = pitch_sim    # v2 maps harmony→pitch slot
            instrument_sim_aligned = timbre_sim  # v2 maps instrument→timbre slot
            # Vocal and literal not in per-match similarity dict; use matrix means
            vocal_sim_aligned = v2_debug.get("vocal_mat_mean", 0.0)
            literal_sim_aligned = v2_debug.get("literal_mat_mean", 0.0)
        else:
            harmony_sim_aligned = 0.0
            vocal_sim_aligned = 0.0
            instrument_sim_aligned = 0.0
            literal_sim_aligned = 0.0

        return TrackSimilarityResult(
            candidate_track_id=candidate_track.track_id,
            candidate_file_path=candidate_track.file_path,
            # Three-view similarity (new)
            overall_static_similarity=round(adjusted_static, 6) if adjusted_static else 0.0,
            overall_dynamic_similarity=round(adjusted_dynamic, 6) if adjusted_dynamic is not None else None,
            overall_combined_similarity=round(adjusted_combined, 6) if adjusted_combined else round(adjusted_static, 6),
            # Legacy (backwards compat)
            overall_similarity=round(adjusted_static, 6) if adjusted_static else 0.0,
            pitch_similarity=round(pitch_sim, 6),
            time_similarity=round(time_sim, 6),
            loudness_similarity=round(loudness_sim, 6),
            timbre_similarity=round(timbre_sim, 6),
            # Aligned v2 breakdown
            harmony_similarity=round(harmony_sim_aligned, 6),
            vocal_similarity=round(vocal_sim_aligned, 6),
            instrument_similarity=round(instrument_sim_aligned, 6),
            literal_similarity=round(literal_sim_aligned, 6),
            # Coverage and metrics
            total_matched_duration_sec=round(total_matched_duration, 3),
            query_coverage=round(query_coverage, 4),
            candidate_coverage=round(candidate_coverage, 4),
            dominant_lane_offset_sec=round(dominant_lane_offset, 3),
            n_matches=len(merged_matches),
            # Match sets
            merged_matches=merged_matches,
            structural_matches=structural_matches,
            vibe_matches=vibe_matches,
            # Debug info
            debug={
                "static_source": "structural_matches",
                "dynamic_source": "vibe_matches",
                "combined_source": "compute_combined_similarity",
                "structural_total_duration_sec": round(
                    sum(m.duration_sec for m in structural_matches), 3
                ),
                "vibe_total_duration_sec": round(
                    sum(m.duration_sec for m in vibe_matches), 3
                ),
                "raw_static_similarity": round(static_sim, 6) if static_sim else None,
                "raw_dynamic_similarity": round(dynamic_sim, 6) if dynamic_sim is not None else None,
                "raw_combined_similarity": round(combined_sim, 6) if combined_sim else None,
                "coverage_factor": round(coverage_factor, 4),
                "lane_durations": {str(k): round(v, 3) for k, v in lane_durations.items()},
                "dominant_lane": dominant_lane if merged_matches else None,
                "alpha": self._alpha,
                "structural_stats": structural_stats,
                "vibe_stats": vibe_stats,
                "static_mnn_debug": scoring_result.static_mnn_debug,
                "dynamic_mnn_debug": scoring_result.dynamic_mnn_debug,
                "merge_debug": scoring_result.merge_debug,
                "v2_debug": scoring_result.v2_debug,
            },
        )

    def _aggregate_match_set(
        self,
        matches: List[MergedMatch],
        match_type: str,
    ) -> Dict[str, Any]:
        """Compute aggregate statistics for a match set."""
        if not matches:
            return {
                "type": match_type,
                "n_matches": 0,
                "total_duration": 0.0,
                "avg_similarity": None,
            }

        total_duration = sum(m.duration_sec for m in matches)
        total_weight = sum(m.duration_sec for m in matches)

        # Use appropriate similarity based on match type
        if match_type == "structural":
            sims = [
                (m.static_similarity or m.similarity.get("overall", 0.0)) * m.duration_sec
                for m in matches
            ]
        else:  # vibe
            sims = [
                (m.dynamic_similarity or m.similarity.get("overall", 0.0)) * m.duration_sec
                for m in matches
            ]

        avg_sim = sum(sims) / max(total_weight, 1e-10)

        return {
            "type": match_type,
            "n_matches": len(matches),
            "total_duration": round(total_duration, 3),
            "avg_similarity": round(avg_sim, 6),
        }

    def _empty_result(
        self,
        candidate_track: Track,
        scoring_result: ScoringResult,
        note: str,
    ) -> TrackSimilarityResult:
        """Create an empty result with zero similarities."""
        return TrackSimilarityResult(
            candidate_track_id=candidate_track.track_id,
            candidate_file_path=candidate_track.file_path,
            overall_static_similarity=0.0,
            overall_dynamic_similarity=None,
            overall_combined_similarity=0.0,
            overall_similarity=0.0,
            pitch_similarity=0.0,
            time_similarity=0.0,
            loudness_similarity=0.0,
            timbre_similarity=0.0,
            total_matched_duration_sec=0.0,
            query_coverage=0.0,
            candidate_coverage=0.0,
            dominant_lane_offset_sec=0.0,
            n_matches=0,
            merged_matches=[],
            structural_matches=[],
            vibe_matches=[],
            debug={
                "note": note,
                "static_mnn_debug": scoring_result.static_mnn_debug,
                "dynamic_mnn_debug": scoring_result.dynamic_mnn_debug,
                "merge_debug": scoring_result.merge_debug,
                "v2_debug": scoring_result.v2_debug,
            },
        )
