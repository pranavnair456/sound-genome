#!/usr/bin/env python3
"""
Sound Genome Enclosure Test Runner
===================================

Produces a single deterministic JSON with three ranked views
(static, dynamic, combined) for a query song against N candidates.

All candidates are scored via Level 2 regardless of Level 1 filtering.
Level 1 results are recorded as metadata only.

Usage:
    python3.12 run_enclosure_test.py \
        --query "/path/to/song_a.mp3" \
        --candidates "/path/to/song_1.mp3" "/path/to/song_2.mp3" ... \
        --output enclosure_test_result.json \
        --alpha 0.5
"""

import sys
import os
import json
import time
import argparse
import logging
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict
from typing import List, Dict, Any, Optional, Set

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sound_genome.storage.sqlite_backend import SQLiteStorage
from sound_genome.retrieval.brute_force import BruteForceRetriever
from sound_genome.retrieval.vibe_retriever import VibeRetriever
from sound_genome.engine import SoundGenomeEngine
from sound_genome.core.audio import load_audio, compute_file_hash
from sound_genome.core.segmenter import segment_audio
from sound_genome.core.extractor import (
    extract_base_segment_features,
    SegmentFeatures,
    aggregate_v2_segment_features,
    extract_harmony_at_scale,
)
from sound_genome.core.fingerprinter import fingerprint_audio
from sound_genome.core.dynamic_extractor import extract_dynamic_features
from sound_genome.core.vibe_descriptor import generate_track_vibe_descriptor
from sound_genome.core.models import (
    Track,
    Segment,
    ConstellationFingerprint,
    SegmentEmbedding,
    HarmonyEmbedding,
    DynamicEmbedding,
    TrackVibeDescriptor,
    TrackSimilarityResult,
)
from sound_genome.core.constants import (
    TARGET_SR,
    FINGERPRINT_VERSION,
    EMBEDDING_VERSION,
    EMBEDDING_VERSION_V2,
    DYNAMIC_EMBEDDING_VERSION,
    VIBE_DESCRIPTOR_VERSION,
    HARMONY_EMBEDDING_VERSION,
    HARMONY_WINDOW_SIZES_SEC,
    BASE_SEGMENT_SEC,
    DEFAULT_STATIC_WEIGHT_ALPHA,
    MAX_CANDIDATES_PER_QUERY,
)
from sound_genome.scoring.scorer import Scorer
from sound_genome.scoring.aggregator import Aggregator
from sound_genome.scoring.similarity import (
    build_track_static_summary_v2,
    compute_static_fallback_similarity,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("enclosure_test")


def run_enclosure_test(
    query_path: str,
    candidate_paths: List[str],
    output_path: str,
    alpha: float = DEFAULT_STATIC_WEIGHT_ALPHA,
    db_path: Optional[str] = None,
    max_match_details: int = 5,
) -> dict:
    """
    Run a complete enclosure test.

    1. Ingest all songs through identical pipeline
    2. Process query through identical extraction functions
    3. Run Level 1 for metadata only
    4. Score ALL candidates via Level 2 (two-pass MNN)
    5. Aggregate, sort three ways, write JSON
    """
    total_start = time.time()

    # =====================================================================
    # SETUP
    # =====================================================================
    if db_path is None:
        db_path = os.path.join(
            os.path.dirname(os.path.abspath(output_path)),
            "enclosure_test.db",
        )

    # Ensure clean state — fresh DB every run for determinism
    if os.path.exists(db_path):
        os.remove(db_path)
        logger.info(f"Removed existing DB: {db_path}")

    storage = SQLiteStorage(db_path)
    retriever = BruteForceRetriever(storage)
    engine = SoundGenomeEngine(
        storage, retriever,
        alpha=alpha,
        enable_vibe_retrieval=True,
    )

    logger.info(f"DB: {db_path}")
    logger.info(f"Alpha: {alpha}")
    logger.info(f"Query: {query_path}")
    logger.info(f"Candidates: {len(candidate_paths)}")

    # =====================================================================
    # PHASE 1: INGEST ALL SONGS
    # =====================================================================
    ingest_start = time.time()
    logger.info("=" * 60)
    logger.info("PHASE 1: INGEST")
    logger.info("=" * 60)

    # Ingest query song
    logger.info(f"Ingesting query: {Path(query_path).name}")
    query_track = engine.ingest(query_path, skip_if_exists=False, extract_dynamic=True)
    if query_track is None:
        raise RuntimeError(f"Failed to ingest query: {query_path}")
    logger.info(
        f"  track_id={query_track.track_id[:8]}, "
        f"duration={query_track.duration_sec:.1f}s, "
        f"segments={query_track.n_segments}"
    )

    # Ingest candidate songs
    candidate_tracks: List[Track] = []
    ingest_log = [
        {
            "index": 0,
            "role": "query",
            "file_name": Path(query_track.file_path).name,
            "track_id": query_track.track_id,
            "duration_sec": round(query_track.duration_sec, 3),
            "n_segments": query_track.n_segments,
        }
    ]

    for i, cpath in enumerate(candidate_paths, 1):
        logger.info(f"Ingesting candidate {i}/{len(candidate_paths)}: {Path(cpath).name}")
        track = engine.ingest(cpath, skip_if_exists=False, extract_dynamic=True)
        if track is None:
            raise RuntimeError(f"Failed to ingest candidate {i}: {cpath}")
        candidate_tracks.append(track)
        logger.info(
            f"  track_id={track.track_id[:8]}, "
            f"duration={track.duration_sec:.1f}s, "
            f"segments={track.n_segments}"
        )
        ingest_log.append({
            "index": i,
            "role": "candidate",
            "file_name": Path(track.file_path).name,
            "track_id": track.track_id,
            "duration_sec": round(track.duration_sec, 3),
            "n_segments": track.n_segments,
        })

    ingest_time = time.time() - ingest_start
    library_stats = engine.get_library_stats()
    logger.info(
        f"Library: {library_stats['n_tracks']} tracks, "
        f"{library_stats['n_segments']} segments, "
        f"{library_stats['n_dynamic_embeddings']} dynamic embeddings, "
        f"{library_stats['n_vibe_descriptors']} vibe descriptors"
    )

    # =====================================================================
    # PHASE 2: PROCESS QUERY AUDIO
    # =====================================================================
    query_proc_start = time.time()
    logger.info("=" * 60)
    logger.info("PHASE 2: PROCESS QUERY")
    logger.info("=" * 60)

    # Load and process query through identical functions used by ingest
    y, sr, query_duration = load_audio(query_path)
    segments_info, _ = segment_audio(y, sr)
    frame_features, segment_features_list = extract_base_segment_features(y, sr, segments_info)
    segment_boundaries = [(s.start_sec, s.end_sec) for s in segments_info]
    query_fingerprints_all = fingerprint_audio(y, sr, segment_boundaries)

    # Non-silent segments only
    non_silent_indices = [i for i, s in enumerate(segments_info) if not s.is_silent]
    query_segments_ns = [segments_info[i] for i in non_silent_indices]
    query_features_ns = [segment_features_list[i] for i in non_silent_indices]
    query_fps_ns = [query_fingerprints_all[i] for i in non_silent_indices]

    logger.info(
        f"Query processed: {len(segments_info)} total segments, "
        f"{len(non_silent_indices)} non-silent"
    )

    # Build query Segment objects
    query_segments: List[Segment] = [
        Segment(
            segment_id=f"query_seg_{i}",
            track_id="query",
            segment_index=seg.index,
            start_sec=seg.start_sec,
            end_sec=seg.end_sec,
            duration_sec=seg.end_sec - seg.start_sec,
            is_silent=seg.is_silent,
            rms_mean=seg.rms_mean,
            fingerprint_version=FINGERPRINT_VERSION,
            embedding_version=EMBEDDING_VERSION,
        )
        for i, seg in enumerate(query_segments_ns)
    ]

    # Build query SegmentEmbedding objects with v2 features
    query_embeddings: List[SegmentEmbedding] = []
    for i, (feat, seg_info) in enumerate(zip(query_features_ns, query_segments_ns)):
        v2_extras: Dict[str, Any] = {}
        if not seg_info.is_silent:
            start_sample = int(seg_info.start_sec * sr)
            end_sample = int(seg_info.end_sec * sr)
            y_seg = y[start_sample:end_sample]
            try:
                start_frame = int(seg_info.start_sec * sr / 512)
                end_frame = int(seg_info.end_sec * sr / 512)
                _, v2_extras = aggregate_v2_segment_features(
                    y_seg, sr, frame_features,
                    start_frame, end_frame,
                    seg_info.start_sec, seg_info.end_sec,
                )
            except Exception as e:
                logger.warning(f"Failed v2 features for query seg {i}: {e}")

        emb = SegmentEmbedding.create(
            segment_id=f"query_seg_{i}",
            track_id="query",
            version=EMBEDDING_VERSION_V2,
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
            key_index=v2_extras.get('key_index'),
            key_confidence=v2_extras.get('key_confidence'),
            chroma_key_relative=v2_extras.get('chroma_key_relative'),
            chroma_flux_mean=v2_extras.get('chroma_flux_mean'),
            chroma_flux_std=v2_extras.get('chroma_flux_std'),
            tonnetz_mean=v2_extras.get('tonnetz_mean'),
            vocal_presence=v2_extras.get('vocal_presence'),
            vocal_timbre_embedding=v2_extras.get('vocal_timbre_embedding'),
            band_timbre_low=v2_extras.get('band_timbre_low'),
            band_timbre_mid=v2_extras.get('band_timbre_mid'),
            band_timbre_high=v2_extras.get('band_timbre_high'),
            harmonic_ratio=v2_extras.get('harmonic_ratio'),
        )
        query_embeddings.append(emb)

    v2_count = sum(1 for e in query_embeddings if e.chroma_key_relative is not None)
    logger.info(f"Query v2 features: {v2_count}/{len(query_embeddings)} segments populated")

    # Extract query dynamic embeddings
    query_dynamic_embeddings: List[DynamicEmbedding] = []
    for i, seg_info in enumerate(query_segments_ns):
        start_sample = int(seg_info.start_sec * sr)
        end_sample = int(seg_info.end_sec * sr)
        segment_audio_data = y[start_sample:end_sample]

        dyn_features = extract_dynamic_features(
            segment_audio_data, sr,
            window_size_sec=seg_info.end_sec - seg_info.start_sec,
        )
        dyn_emb = DynamicEmbedding.create(
            segment_id=f"query_seg_{i}",
            track_id="query",
            version=DYNAMIC_EMBEDDING_VERSION,
            window_size_sec=seg_info.end_sec - seg_info.start_sec,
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
        query_dynamic_embeddings.append(dyn_emb)

    logger.info(f"Query dynamic embeddings: {len(query_dynamic_embeddings)}")

    # Generate query vibe descriptor (for L1 vibe lane metadata)
    query_vibe_descriptor: Optional[TrackVibeDescriptor] = None
    if query_dynamic_embeddings:
        query_vibe_descriptor = generate_track_vibe_descriptor(
            track_id="query",
            dynamic_embeddings=query_dynamic_embeddings,
        )

    query_proc_time = time.time() - query_proc_start

    # =====================================================================
    # PHASE 3: LEVEL 1 RETRIEVAL (metadata only)
    # =====================================================================
    level1_start = time.time()
    logger.info("=" * 60)
    logger.info("PHASE 3: LEVEL 1 RETRIEVAL (metadata only)")
    logger.info("=" * 60)

    exclude_track_ids: Set[str] = set()
    file_hash = compute_file_hash(query_path)
    existing = storage.get_track_by_hash(file_hash)
    if existing:
        exclude_track_ids.add(existing.track_id)

    # Constellation lane
    constellation_candidates = retriever.find_candidates(
        query_fingerprints=query_fps_ns,
        exclude_track_ids=exclude_track_ids,
        max_candidates=MAX_CANDIDATES_PER_QUERY,
    )
    constellation_track_ids = [c.track_id for c in constellation_candidates]
    total_hash_matches = sum(c.hash_matches for c in constellation_candidates)

    logger.info(
        f"Constellation lane: {len(constellation_candidates)} candidates, "
        f"{total_hash_matches} hash matches"
    )

    # Vibe lane
    vibe_track_ids = []
    if query_vibe_descriptor:
        vibe_retriever = VibeRetriever(storage)
        vibe_candidates = vibe_retriever.find_candidates_by_descriptor(
            query_descriptor=query_vibe_descriptor,
            exclude_track_ids=exclude_track_ids,
        )
        vibe_track_ids = [c.track_id for c in vibe_candidates]
        logger.info(f"Vibe lane: {len(vibe_candidates)} candidates")
    else:
        vibe_candidates = []
        logger.info("Vibe lane: skipped (no vibe descriptor)")

    # Union
    all_l1_track_ids = list(set(constellation_track_ids + vibe_track_ids))

    # Build per-candidate L1 metadata lookup
    l1_lanes_by_track: Dict[str, List[str]] = {}
    for tid in constellation_track_ids:
        l1_lanes_by_track.setdefault(tid, []).append("constellation")
    for tid in vibe_track_ids:
        l1_lanes_by_track.setdefault(tid, []).append("vibe")

    level1_time = time.time() - level1_start

    logger.info(f"L1 union: {len(all_l1_track_ids)} unique candidates")
    # Log which candidates were NOT found by L1
    candidate_track_ids_set = {ct.track_id for ct in candidate_tracks}
    l1_found_set = set(all_l1_track_ids)
    l1_missed = candidate_track_ids_set - l1_found_set
    if l1_missed:
        missed_names = []
        for ct in candidate_tracks:
            if ct.track_id in l1_missed:
                missed_names.append(Path(ct.file_path).name)
        logger.info(
            f"L1 missed {len(l1_missed)} candidate(s) "
            f"(will still be scored in L2): {missed_names}"
        )

    # =====================================================================
    # PHASE 3.5: BUILD QUERY FINGERPRINTS AND HARMONY EMBEDDINGS FOR V2
    # =====================================================================
    logger.info("=" * 60)
    logger.info("PHASE 3.5: QUERY V2 DATA (fingerprints + harmony)")
    logger.info("=" * 60)

    # Build query fingerprint objects for literal similarity
    query_fp_objects: List[ConstellationFingerprint] = []
    for i, fp_data in enumerate(query_fps_ns):
        query_fp_objects.append(ConstellationFingerprint.create(
            segment_id=f"query_seg_{i}",
            track_id="query",
            hashes=fp_data,
            version=FINGERPRINT_VERSION,
        ))
    logger.info(f"Query fingerprint objects: {len(query_fp_objects)}")

    # Build query harmony embeddings at all scales
    query_harmony_embeddings: List[HarmonyEmbedding] = []
    for window_sec in HARMONY_WINDOW_SIZES_SEC:
        if window_sec == BASE_SEGMENT_SEC:
            # 2s: one per non-silent segment
            for i, seg_info in enumerate(query_segments_ns):
                start_sample = int(seg_info.start_sec * sr)
                end_sample = int(seg_info.end_sec * sr)
                y_win = y[start_sample:end_sample]
                try:
                    ki, kc, kr, tn, fm, fs = extract_harmony_at_scale(
                        y_win, sr, window_sec
                    )
                    query_harmony_embeddings.append(HarmonyEmbedding.create(
                        segment_id=f"query_seg_{i}",
                        track_id="query",
                        version=HARMONY_EMBEDDING_VERSION,
                        window_size_sec=window_sec,
                        key_index=ki, key_confidence=kc,
                        chroma_key_relative=kr, tonnetz_mean=tn,
                        chroma_flux_mean=fm, chroma_flux_std=fs,
                    ))
                except Exception as e:
                    logger.warning(f"Failed query harmony (2s) for seg {i}: {e}")
        else:
            n_base_segs = int(window_sec / BASE_SEGMENT_SEC)
            for start_idx in range(len(query_segments_ns) - n_base_segs + 1):
                seg_info = query_segments_ns[start_idx]
                win_start = seg_info.start_sec
                win_end = min(win_start + window_sec, query_duration)
                if (win_end - win_start) < window_sec * 0.5:
                    continue
                start_sample = int(win_start * sr)
                end_sample = int(win_end * sr)
                y_win = y[start_sample:end_sample]
                try:
                    ki, kc, kr, tn, fm, fs = extract_harmony_at_scale(
                        y_win, sr, win_end - win_start
                    )
                    query_harmony_embeddings.append(HarmonyEmbedding.create(
                        segment_id=f"query_seg_{start_idx}",
                        track_id="query",
                        version=HARMONY_EMBEDDING_VERSION,
                        window_size_sec=window_sec,
                        key_index=ki, key_confidence=kc,
                        chroma_key_relative=kr, tonnetz_mean=tn,
                        chroma_flux_mean=fm, chroma_flux_std=fs,
                    ))
                except Exception as e:
                    logger.warning(
                        f"Failed query harmony ({window_sec}s) at {win_start:.1f}s: {e}"
                    )

    # Group query harmony embeddings by window size
    query_harmony_by_scale: Dict[float, List[HarmonyEmbedding]] = defaultdict(list)
    for he in query_harmony_embeddings:
        query_harmony_by_scale[he.window_size_sec].append(he)
    logger.info(
        f"Query harmony embeddings: {len(query_harmony_embeddings)} total, "
        f"scales: {sorted(query_harmony_by_scale.keys())}"
    )

    # =====================================================================
    # PHASE 4: LEVEL 2 SCORING (ALL candidates)
    # =====================================================================
    level2_start = time.time()
    logger.info("=" * 60)
    logger.info("PHASE 4: LEVEL 2 SCORING (all candidates)")
    logger.info("=" * 60)

    scorer = Scorer(alpha=alpha)
    aggregator = Aggregator(alpha=alpha)
    results: List[TrackSimilarityResult] = []
    candidate_data_for_fallback: List[Dict[str, Any]] = []

    for ci, ct in enumerate(candidate_tracks, 1):
        logger.info(f"Scoring {ci}/{len(candidate_tracks)}: {Path(ct.file_path).name}")

        # Load candidate data from DB
        cand_segments = storage.get_non_silent_segments_for_track(ct.track_id)
        cand_embeddings = storage.get_embeddings_for_track(ct.track_id)

        # Filter embeddings to non-silent segments
        cand_segment_ids = {s.segment_id for s in cand_segments}
        cand_embeddings = [e for e in cand_embeddings if e.segment_id in cand_segment_ids]

        # Get dynamic embeddings
        cand_dynamic_embeddings = storage.get_dynamic_embeddings_for_track(ct.track_id)
        cand_dynamic_embeddings = [
            e for e in cand_dynamic_embeddings if e.segment_id in cand_segment_ids
        ]

        # Get candidate fingerprints and harmony embeddings for v2 scoring
        cand_fingerprints = storage.get_fingerprints_for_track(ct.track_id)
        cand_fingerprints = [
            f for f in cand_fingerprints if f.segment_id in cand_segment_ids
        ]
        cand_harmony_list = storage.get_harmony_embeddings_for_track(ct.track_id)
        cand_harmony_by_scale: Dict[float, List[HarmonyEmbedding]] = defaultdict(list)
        for he in cand_harmony_list:
            cand_harmony_by_scale[he.window_size_sec].append(he)

        logger.info(
            f"  segments={len(cand_segments)}, "
            f"embeddings={len(cand_embeddings)}, "
            f"dynamic={len(cand_dynamic_embeddings)}, "
            f"fingerprints={len(cand_fingerprints)}, "
            f"harmony={len(cand_harmony_list)}"
        )

        # Score via two-pass MNN with v2 data
        scoring_result = scorer.score_candidate(
            query_segments=query_segments,
            query_embeddings=query_embeddings,
            candidate_segments=cand_segments,
            candidate_embeddings=cand_embeddings,
            candidate_track_id=ct.track_id,
            query_dynamic_embeddings=query_dynamic_embeddings,
            candidate_dynamic_embeddings=cand_dynamic_embeddings,
            query_fingerprints=query_fp_objects if query_fp_objects else None,
            candidate_fingerprints=cand_fingerprints if cand_fingerprints else None,
            query_harmony_embeddings=dict(query_harmony_by_scale) if query_harmony_by_scale else None,
            candidate_harmony_embeddings=dict(cand_harmony_by_scale) if cand_harmony_by_scale else None,
        )

        # Aggregate
        result = aggregator.aggregate(
            query_duration_sec=query_duration,
            candidate_track=ct,
            scoring_result=scoring_result,
        )

        # Attach L1 lane metadata
        result.retrieval_lanes = l1_lanes_by_track.get(ct.track_id, [])

        results.append(result)
        candidate_data_for_fallback.append({
            "embeddings": cand_embeddings,
            "fingerprints": cand_fingerprints,
        })
        logger.info(
            f"  static={result.overall_static_similarity:.4f}, "
            f"dynamic={result.overall_dynamic_similarity if result.overall_dynamic_similarity is not None else 'N/A'}, "
            f"combined={result.overall_combined_similarity:.4f}, "
            f"matches={result.n_matches}, "
            f"duration={result.total_matched_duration_sec:.1f}s"
        )

    level2_time = time.time() - level2_start

    # =====================================================================
    # PHASE 4.5: STATIC FALLBACK (if any candidate has static_aligned==0)
    # =====================================================================
    fallback_needed = any(
        r.overall_static_similarity == 0.0 or len(r.structural_matches) == 0
        for r in results
    )

    if fallback_needed and results:
        logger.info("=" * 60)
        logger.info("PHASE 4.5: STATIC FALLBACK (track-level materials similarity)")
        logger.info("=" * 60)

        query_summary = build_track_static_summary_v2(
            query_embeddings, query_fp_objects
        )
        logger.info(
            f"Query summary: {query_summary.n_segments_used} segments, "
            f"key={query_summary.estimated_key}, "
            f"hashes={len(query_summary.hash_set)}"
        )

        for result, cand_data in zip(results, candidate_data_for_fallback):
            cand_summary = build_track_static_summary_v2(
                cand_data["embeddings"], cand_data["fingerprints"]
            )
            fb = compute_static_fallback_similarity(query_summary, cand_summary)
            result.static_fallback_similarity = fb["overall"]
            result.static_fallback_breakdown = {
                "harmony": fb["harmony"],
                "vocal": fb["vocal"],
                "instrument": fb["instrument"],
                "literal": fb["literal"],
            }
            logger.info(
                f"  {Path(result.candidate_file_path).name}: "
                f"fallback={fb['overall']:.4f} "
                f"(h={fb['harmony']:.3f} v={fb['vocal']:.3f} "
                f"i={fb['instrument']:.3f} l={fb['literal']:.3f})"
            )
    else:
        logger.info("Static fallback: not needed (all candidates have structural matches)")

    total_time = time.time() - total_start

    # =====================================================================
    # PHASE 5: BUILD OUTPUT
    # =====================================================================
    logger.info("=" * 60)
    logger.info("PHASE 5: BUILD OUTPUT")
    logger.info("=" * 60)

    def build_match_detail(m) -> dict:
        """Serialize a MergedMatch to dict."""
        return {
            "query_start_sec": m.query_start_sec,
            "query_end_sec": m.query_end_sec,
            "candidate_start_sec": m.candidate_start_sec,
            "candidate_end_sec": m.candidate_end_sec,
            "duration_sec": m.duration_sec,
            "offset_sec": m.offset_sec,
            "lane_id": m.lane_id,
            "static_similarity": m.static_similarity,
            "dynamic_similarity": m.dynamic_similarity,
            "combined_similarity": m.combined_similarity,
            "constituent_matches": m.constituent_matches,
        }

    def build_candidate_entry(t: TrackSimilarityResult, rank: int) -> dict:
        """Build a ranked candidate entry."""
        structural = [
            build_match_detail(m)
            for m in (t.structural_matches or [])[:max_match_details]
        ]
        vibe = [
            build_match_detail(m)
            for m in (t.vibe_matches or [])[:max_match_details]
        ]

        return {
            "rank": rank,
            "file_path": t.candidate_file_path,
            "file_name": Path(t.candidate_file_path).name,
            "track_id": t.candidate_track_id,
            "static_score": t.overall_static_similarity,
            "dynamic_score": t.overall_dynamic_similarity,
            "combined_score": t.overall_combined_similarity,
            "static_breakdown_v1": {
                "pitch": t.pitch_similarity,
                "time": t.time_similarity,
                "loudness": t.loudness_similarity,
                "timbre": t.timbre_similarity,
            },
            "static_breakdown_v2_aligned": {
                "harmony": t.harmony_similarity,
                "vocal": t.vocal_similarity,
                "instrument": t.instrument_similarity,
                "literal": t.literal_similarity,
            },
            "static_fallback_score": t.static_fallback_similarity,
            "static_fallback_breakdown": t.static_fallback_breakdown,
            "total_matched_duration_sec": t.total_matched_duration_sec,
            "query_coverage": t.query_coverage,
            "candidate_coverage": t.candidate_coverage,
            "n_structural_matches": len(t.structural_matches) if t.structural_matches else 0,
            "n_vibe_matches": len(t.vibe_matches) if t.vibe_matches else 0,
            "n_total_matches": t.n_matches,
            "dominant_lane_offset_sec": t.dominant_lane_offset_sec,
            "retrieval_lanes_found_by": t.retrieval_lanes,
            "top_structural_matches": structural,
            "top_vibe_matches": vibe,
        }

    # Sort three ways
    by_static = sorted(
        results,
        key=lambda t: -(t.overall_static_similarity or 0.0),
    )
    by_dynamic = sorted(
        results,
        key=lambda t: -(t.overall_dynamic_similarity or 0.0),
    )
    by_combined = sorted(
        results,
        key=lambda t: -(t.overall_combined_similarity or 0.0),
    )

    output = {
        "schema_version": "enclosure_test_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "parameters": {
            "alpha": alpha,
            "max_match_details": max_match_details,
            "fingerprint_version": FINGERPRINT_VERSION,
            "embedding_version": EMBEDDING_VERSION_V2,
            "dynamic_embedding_version": DYNAMIC_EMBEDDING_VERSION,
            "vibe_descriptor_version": VIBE_DESCRIPTOR_VERSION,
            "target_sr": TARGET_SR,
            "db_path": db_path,
        },
        "query": {
            "file_path": str(Path(query_path).resolve()),
            "file_name": Path(query_path).name,
            "duration_sec": round(query_duration, 3),
            "n_segments": len(segments_info),
            "n_non_silent_segments": len(non_silent_indices),
            "n_dynamic_embeddings": len(query_dynamic_embeddings),
        },
        "level1_metadata": {
            "constellation_candidates": constellation_track_ids,
            "vibe_candidates": vibe_track_ids,
            "all_unique_candidates": all_l1_track_ids,
            "n_constellation": len(constellation_candidates),
            "n_vibe": len(vibe_candidates),
            "n_unique": len(all_l1_track_ids),
            "total_hash_matches": total_hash_matches,
            "candidates_missed_by_l1": [
                Path(ct.file_path).name
                for ct in candidate_tracks
                if ct.track_id in l1_missed
            ],
        },
        "rankings": {
            "by_static": [
                build_candidate_entry(t, i + 1)
                for i, t in enumerate(by_static)
            ],
            "by_dynamic": [
                build_candidate_entry(t, i + 1)
                for i, t in enumerate(by_dynamic)
            ],
            "by_combined": [
                build_candidate_entry(t, i + 1)
                for i, t in enumerate(by_combined)
            ],
        },
        "timing": {
            "ingest_sec": round(ingest_time, 4),
            "query_processing_sec": round(query_proc_time, 4),
            "level1_sec": round(level1_time, 4),
            "level2_sec": round(level2_time, 4),
            "total_sec": round(total_time, 4),
        },
        "library_stats": library_stats,
        "ingest_log": ingest_log,
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    logger.info(f"Output written: {output_path}")

    # =====================================================================
    # PRINT SUMMARY
    # =====================================================================
    print()
    print("=" * 100)
    print("ENCLOSURE TEST RESULTS")
    print("=" * 100)
    print(f"Query: {Path(query_path).name} ({query_duration:.1f}s)")
    print(f"Alpha: {alpha}")
    print(f"Candidates: {len(candidate_tracks)}")
    print(f"L1 found: {len(all_l1_track_ids)}/{len(candidate_tracks)}")
    print(f"Time: ingest={ingest_time:.1f}s, L2={level2_time:.1f}s, total={total_time:.1f}s")
    print()

    # Column widths
    name_w = 35
    score_w = 8

    if fallback_needed:
        header = (
            f"{'Rank':<5} "
            f"{'By Static':<{name_w}} {'Aligned':<{score_w}} {'Fallback':<{score_w}} "
            f"{'By Combined':<{name_w}} {'Score':<{score_w}}"
        )
        print(header)
        print("-" * len(header))

        for i in range(len(results)):
            s = by_static[i]
            c = by_combined[i]
            s_name = Path(s.candidate_file_path).stem[:name_w - 2]
            c_name = Path(c.candidate_file_path).stem[:name_w - 2]
            s_score = f"{s.overall_static_similarity:.4f}"
            fb_score = (
                f"{s.static_fallback_similarity:.4f}"
                if s.static_fallback_similarity is not None else "N/A"
            )
            c_score = f"{c.overall_combined_similarity:.4f}"
            print(
                f"{i+1:<5} "
                f"{s_name:<{name_w}} {s_score:<{score_w}} {fb_score:<{score_w}} "
                f"{c_name:<{name_w}} {c_score:<{score_w}}"
            )
    else:
        header = (
            f"{'Rank':<5} "
            f"{'By Static':<{name_w}} {'Score':<{score_w}} "
            f"{'By Dynamic':<{name_w}} {'Score':<{score_w}} "
            f"{'By Combined':<{name_w}} {'Score':<{score_w}}"
        )
        print(header)
        print("-" * len(header))

        for i in range(len(results)):
            s = by_static[i]
            d = by_dynamic[i]
            c = by_combined[i]
            s_name = Path(s.candidate_file_path).stem[:name_w - 2]
            d_name = Path(d.candidate_file_path).stem[:name_w - 2]
            c_name = Path(c.candidate_file_path).stem[:name_w - 2]
            s_score = f"{s.overall_static_similarity:.4f}"
            d_score = (
                f"{d.overall_dynamic_similarity:.4f}"
                if d.overall_dynamic_similarity is not None else "N/A"
            )
            c_score = f"{c.overall_combined_similarity:.4f}"
            print(
                f"{i+1:<5} "
                f"{s_name:<{name_w}} {s_score:<{score_w}} "
                f"{d_name:<{name_w}} {d_score:<{score_w}} "
                f"{c_name:<{name_w}} {c_score:<{score_w}}"
            )

    print()
    print(f"Full results: {output_path}")
    print(f"Database: {db_path}")

    storage.close()
    return output


def main():
    parser = argparse.ArgumentParser(
        description="Sound Genome Enclosure Test Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
    python3.12 run_enclosure_test.py \\
        --query "/path/to/song_a.mp3" \\
        --candidates "/path/to/song_1.mp3" "/path/to/song_2.mp3" \\
        --output enclosure_test_result.json \\
        --alpha 0.5
        """,
    )
    parser.add_argument(
        "--query", required=True,
        help="Path to query song (Song A)",
    )
    parser.add_argument(
        "--candidates", nargs="+", required=True,
        help="Paths to candidate songs (or a directory)",
    )
    parser.add_argument(
        "--output", required=True,
        help="Output JSON path",
    )
    parser.add_argument(
        "--alpha", type=float, default=DEFAULT_STATIC_WEIGHT_ALPHA,
        help=f"Static weight alpha for combined score (default: {DEFAULT_STATIC_WEIGHT_ALPHA})",
    )
    parser.add_argument(
        "--db", default=None,
        help="DB path (default: enclosure_test.db next to output file)",
    )
    parser.add_argument(
        "--max-match-details", type=int, default=5,
        help="Max match details per lane per candidate (default: 5)",
    )

    args = parser.parse_args()

    # Resolve candidate paths — if a directory is given, find audio files in it
    candidate_paths = []
    audio_extensions = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac"}
    for p in args.candidates:
        path = Path(p)
        if path.is_dir():
            for f in sorted(path.iterdir()):
                if f.suffix.lower() in audio_extensions and not f.name.startswith("."):
                    candidate_paths.append(str(f))
        elif path.is_file():
            candidate_paths.append(str(path))
        else:
            print(f"WARNING: Path not found: {p}", file=sys.stderr)

    if not candidate_paths:
        print("ERROR: No candidate audio files found.", file=sys.stderr)
        sys.exit(1)

    logger.info(f"Resolved {len(candidate_paths)} candidate files")

    run_enclosure_test(
        query_path=args.query,
        candidate_paths=candidate_paths,
        output_path=args.output,
        alpha=args.alpha,
        db_path=args.db,
        max_match_details=args.max_match_details,
    )


if __name__ == "__main__":
    main()
