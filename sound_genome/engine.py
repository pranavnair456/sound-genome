"""
Sound Genome Engine: Main orchestrator for ingestion and query.

This module provides the high-level API for:
- Ingesting audio files into the library
- Querying for similar tracks

Updated for:
- Dynamic embedding extraction and storage
- Track-level vibe descriptor generation
- Two-pass MNN (structural + vibe matches)
- Three-view similarity output
- Multi-lane retrieval (constellation + vibe)
"""

import time
import logging
from collections import defaultdict
from pathlib import Path
from typing import List, Optional, Dict, Any, Set, Union

import numpy as np

from .core.audio import load_audio, compute_file_hash, validate_audio
from .core.segmenter import segment_audio, BaseSegmentInfo
from .core.extractor import (
    extract_base_segment_features,
    SegmentFeatures,
    FrameLevelFeatures,
    aggregate_v2_segment_features,
    extract_harmony_at_scale,
)
from .core.fingerprinter import fingerprint_audio
from .core.dynamic_extractor import extract_dynamic_features, DynamicFeatures
from .core.vibe_descriptor import generate_track_vibe_descriptor
from .core.models import (
    Track,
    Segment,
    ConstellationFingerprint,
    SegmentEmbedding,
    DynamicEmbedding,
    HarmonyEmbedding,
    TrackVibeDescriptor,
    QueryResult,
    TrackSimilarityResult,
)
from .core.constants import (
    TARGET_SR,
    FINGERPRINT_VERSION,
    EMBEDDING_VERSION,
    EMBEDDING_VERSION_V2,
    DYNAMIC_EMBEDDING_VERSION,
    VIBE_DESCRIPTOR_VERSION,
    HARMONY_EMBEDDING_VERSION,
    MAX_CANDIDATES_PER_QUERY,
    DEFAULT_STATIC_WEIGHT_ALPHA,
    BASE_SEGMENT_SEC,
    HARMONY_WINDOW_SIZES_SEC,
)
from .storage.base import StorageBackend
from .retrieval.base import Retriever, CandidateResult
from .retrieval.vibe_retriever import VibeRetriever, CombinedRetriever
from .scoring.scorer import Scorer, ScoringResult
from .scoring.aggregator import Aggregator
from .scoring.similarity import (
    build_track_static_summary_v2,
    compute_static_fallback_similarity,
)

logger = logging.getLogger(__name__)


class SoundGenomeEngine:
    """
    Main engine for Sound Genome.

    Orchestrates:
    - Audio ingestion (load → segment → extract → fingerprint → store)
    - Dynamic embedding extraction and vibe descriptor generation
    - Similarity queries (Level 1 retrieval → Level 2 scoring → aggregation)
    - Two-pass MNN (structural + vibe matches)
    - Three-view similarity output (static, dynamic, combined)
    """

    def __init__(
        self,
        storage: StorageBackend,
        retriever: Retriever,
        alpha: float = DEFAULT_STATIC_WEIGHT_ALPHA,
        enable_vibe_retrieval: bool = True,
    ):
        """
        Initialize the engine.

        Args:
            storage: Storage backend for persistence
            retriever: Level 1 retriever for constellation-based candidate selection
            alpha: Weight for static similarity in combined score (default 0.5)
            enable_vibe_retrieval: Whether to use vibe descriptor lane for retrieval
        """
        self.storage = storage
        self.retriever = retriever
        self._alpha = alpha
        self._enable_vibe_retrieval = enable_vibe_retrieval

        # Initialize vibe retriever if enabled
        self.vibe_retriever: Optional[VibeRetriever] = None
        self.combined_retriever: Optional[CombinedRetriever] = None
        if enable_vibe_retrieval:
            self.vibe_retriever = VibeRetriever(storage)
            self.combined_retriever = CombinedRetriever(retriever, self.vibe_retriever)

        self.scorer = Scorer(alpha=alpha)
        self.aggregator = Aggregator(alpha=alpha)

    def ingest(
        self,
        file_path: str,
        metadata: Optional[Dict[str, Any]] = None,
        skip_if_exists: bool = True,
        extract_dynamic: bool = True,
    ) -> Optional[Track]:
        """
        Ingest an audio file into the library.

        Pipeline:
        1. Load and preprocess audio
        2. Check for duplicates (by file hash)
        3. Segment into base segments
        4. Extract static features for each segment
        5. Extract dynamic features for each segment (trajectories, groove, etc.)
        6. Generate fingerprints
        7. Generate track-level vibe descriptor
        8. Store everything

        Args:
            file_path: Path to audio file
            metadata: Optional user metadata
            skip_if_exists: Skip if file already ingested
            extract_dynamic: Whether to extract dynamic embeddings

        Returns:
            Track record if successful, None if skipped/failed
        """
        file_path = str(Path(file_path).resolve())
        logger.info(f"Ingesting: {file_path}")

        # Compute file hash for duplicate detection
        file_hash = compute_file_hash(file_path)
        logger.debug(f"File hash: {file_hash[:16]}...")

        # Check for existing track
        existing = self.storage.get_track_by_hash(file_hash)
        if existing and skip_if_exists:
            logger.info(f"Skipping duplicate: {file_path} (track_id={existing.track_id})")
            return None

        # Load audio
        y, sr, duration_sec = load_audio(file_path)
        logger.debug(f"Loaded: {duration_sec:.2f}s, {sr}Hz, {len(y)} samples")

        if not validate_audio(y, sr):
            logger.warning(f"Invalid audio: {file_path}")
            return None

        # Segment
        segments_info, silence_threshold = segment_audio(y, sr)
        n_segments = len(segments_info)
        n_non_silent = sum(1 for s in segments_info if not s.is_silent)
        logger.debug(f"Segmented: {n_segments} segments, {n_non_silent} non-silent")

        # Extract static features
        frame_features, segment_features_list = extract_base_segment_features(y, sr, segments_info)
        logger.debug(f"Extracted static features for {len(segment_features_list)} segments")

        # Generate fingerprints
        segment_boundaries = [(s.start_sec, s.end_sec) for s in segments_info]
        fingerprints_data = fingerprint_audio(y, sr, segment_boundaries)
        total_hashes = sum(len(fp) for fp in fingerprints_data)
        logger.debug(f"Generated {total_hashes} hashes across {len(fingerprints_data)} segments")

        # Create Track record
        track = Track.create(
            file_path=file_path,
            file_hash=file_hash,
            duration_sec=duration_sec,
            sample_rate=sr,
            n_segments=n_segments,
            fingerprint_version=FINGERPRINT_VERSION,
            embedding_version=EMBEDDING_VERSION,
            dynamic_embedding_version=DYNAMIC_EMBEDDING_VERSION if extract_dynamic else "",
            vibe_descriptor_version=VIBE_DESCRIPTOR_VERSION if extract_dynamic else "",
        )
        if metadata:
            track.metadata = metadata

        # Create Segment records
        segment_records: List[Segment] = []
        for seg_info in segments_info:
            segment = Segment.create(
                track_id=track.track_id,
                segment_index=seg_info.index,
                start_sec=seg_info.start_sec,
                end_sec=seg_info.end_sec,
                is_silent=seg_info.is_silent,
                rms_mean=seg_info.rms_mean,
                fingerprint_version=FINGERPRINT_VERSION,
                embedding_version=EMBEDDING_VERSION,
            )
            segment_records.append(segment)

        # Create Fingerprint records
        fingerprint_records: List[ConstellationFingerprint] = []
        for seg_rec, fp_data in zip(segment_records, fingerprints_data):
            fp = ConstellationFingerprint.create(
                segment_id=seg_rec.segment_id,
                track_id=track.track_id,
                hashes=fp_data,
                version=FINGERPRINT_VERSION,
            )
            fingerprint_records.append(fp)

        # Create static Embedding records (v1 + v2 features)
        embedding_records: List[SegmentEmbedding] = []
        for seg_rec, seg_info, seg_feats in zip(
            segment_records, segments_info, segment_features_list
        ):
            # Extract v2 features for non-silent segments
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
                    logger.warning(
                        f"Failed to extract v2 features for segment "
                        f"{seg_rec.segment_id}: {e}"
                    )

            emb = SegmentEmbedding.create(
                segment_id=seg_rec.segment_id,
                track_id=track.track_id,
                version=EMBEDDING_VERSION_V2,
                chroma_mean=seg_feats.chroma_mean,
                chroma_std=seg_feats.chroma_std,
                tempo=seg_feats.tempo,
                onset_rate=seg_feats.onset_rate,
                rhythm_fingerprint=seg_feats.rhythm_fingerprint,
                rms_mean=seg_feats.rms_mean,
                rms_std=seg_feats.rms_std,
                dynamic_range=seg_feats.dynamic_range,
                energy_envelope=seg_feats.energy_envelope,
                spectral_centroid_mean=seg_feats.spectral_centroid_mean,
                spectral_centroid_std=seg_feats.spectral_centroid_std,
                spectral_bandwidth_mean=seg_feats.spectral_bandwidth_mean,
                spectral_bandwidth_std=seg_feats.spectral_bandwidth_std,
                spectral_flatness_mean=seg_feats.spectral_flatness_mean,
                spectral_flatness_std=seg_feats.spectral_flatness_std,
                mfcc_mean=seg_feats.mfcc_mean,
                mfcc_std=seg_feats.mfcc_std,
                # v2 fields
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
            embedding_records.append(emb)

        # Log v2 feature population
        v2_count = sum(1 for e in embedding_records if e.chroma_key_relative is not None)
        logger.info(
            f"v2 features: {v2_count}/{len(embedding_records)} segments populated"
        )

        # Extract dynamic embeddings (for non-silent segments)
        dynamic_embedding_records: List[DynamicEmbedding] = []
        if extract_dynamic:
            for seg_rec, seg_info in zip(segment_records, segments_info):
                if seg_info.is_silent:
                    continue

                # Extract segment audio
                start_sample = int(seg_info.start_sec * sr)
                end_sample = int(seg_info.end_sec * sr)
                seg_audio_data = y[start_sample:end_sample]

                # Extract dynamic features
                try:
                    dyn_features = extract_dynamic_features(
                        seg_audio_data, sr,
                        window_size_sec=seg_info.end_sec - seg_info.start_sec,
                    )

                    dyn_emb = DynamicEmbedding.create(
                        segment_id=seg_rec.segment_id,
                        track_id=track.track_id,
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
                    dynamic_embedding_records.append(dyn_emb)
                except Exception as e:
                    logger.warning(f"Failed to extract dynamic features for segment {seg_rec.segment_id}: {e}")

            logger.debug(f"Extracted dynamic features for {len(dynamic_embedding_records)} segments")

        # Extract multi-scale harmony embeddings (8s, 16s, 32s from raw audio)
        harmony_records: List[HarmonyEmbedding] = []
        non_silent_seg_records = [
            sr_rec for sr_rec, si in zip(segment_records, segments_info)
            if not si.is_silent
        ]
        for window_sec in HARMONY_WINDOW_SIZES_SEC:
            if window_sec == BASE_SEGMENT_SEC:
                # 2s harmony already in SegmentEmbedding v2 fields; also store
                # as HarmonyEmbedding for uniform multi-scale retrieval
                for seg_rec, seg_info in zip(segment_records, segments_info):
                    if seg_info.is_silent:
                        continue
                    start_sample = int(seg_info.start_sec * sr)
                    end_sample = int(seg_info.end_sec * sr)
                    y_win = y[start_sample:end_sample]
                    try:
                        ki, kc, kr, tn, fm, fs = extract_harmony_at_scale(
                            y_win, sr, window_sec
                        )
                        harmony_records.append(HarmonyEmbedding.create(
                            segment_id=seg_rec.segment_id,
                            track_id=track.track_id,
                            version=HARMONY_EMBEDDING_VERSION,
                            window_size_sec=window_sec,
                            key_index=ki, key_confidence=kc,
                            chroma_key_relative=kr, tonnetz_mean=tn,
                            chroma_flux_mean=fm, chroma_flux_std=fs,
                        ))
                    except Exception as e:
                        logger.warning(
                            f"Failed harmony extraction (2s) for "
                            f"{seg_rec.segment_id}: {e}"
                        )
            else:
                # Larger windows: slide across track in steps of BASE_SEGMENT_SEC
                n_base_segs = int(window_sec / BASE_SEGMENT_SEC)
                for start_idx in range(0, len(non_silent_seg_records) - n_base_segs + 1):
                    anchor_seg = non_silent_seg_records[start_idx]
                    # Find the corresponding segment_info for start/end times
                    anchor_info = segments_info[
                        next(
                            i for i, si in enumerate(segments_info)
                            if not si.is_silent
                            and segment_records[i].segment_id == anchor_seg.segment_id
                        )
                    ]
                    win_start_sec = anchor_info.start_sec
                    win_end_sec = win_start_sec + window_sec
                    # Clamp to track duration
                    win_end_sec = min(win_end_sec, duration_sec)
                    actual_win = win_end_sec - win_start_sec
                    if actual_win < window_sec * 0.5:
                        continue  # Skip short tail windows

                    start_sample = int(win_start_sec * sr)
                    end_sample = int(win_end_sec * sr)
                    y_win = y[start_sample:end_sample]
                    try:
                        ki, kc, kr, tn, fm, fs = extract_harmony_at_scale(
                            y_win, sr, actual_win
                        )
                        harmony_records.append(HarmonyEmbedding.create(
                            segment_id=anchor_seg.segment_id,
                            track_id=track.track_id,
                            version=HARMONY_EMBEDDING_VERSION,
                            window_size_sec=window_sec,
                            key_index=ki, key_confidence=kc,
                            chroma_key_relative=kr, tonnetz_mean=tn,
                            chroma_flux_mean=fm, chroma_flux_std=fs,
                        ))
                    except Exception as e:
                        logger.warning(
                            f"Failed harmony extraction ({window_sec}s) at "
                            f"{win_start_sec:.1f}s: {e}"
                        )

        logger.debug(f"Extracted {len(harmony_records)} multi-scale harmony embeddings")

        # Store everything
        self.storage.insert_track(track)
        self.storage.insert_segments(segment_records)
        self.storage.insert_fingerprints(fingerprint_records)
        self.storage.insert_embeddings(embedding_records)
        self.storage.index_hashes(fingerprint_records)

        # Store harmony embeddings
        if harmony_records:
            self.storage.insert_harmony_embeddings(harmony_records)

        # Store dynamic embeddings
        if dynamic_embedding_records:
            self.storage.insert_dynamic_embeddings(dynamic_embedding_records)

            # Generate and store vibe descriptor
            vibe_descriptor = generate_track_vibe_descriptor(
                track_id=track.track_id,
                dynamic_embeddings=dynamic_embedding_records,
            )
            self.storage.insert_vibe_descriptor(vibe_descriptor)
            logger.debug(f"Generated vibe descriptor for track {track.track_id}")

        logger.info(f"Ingested: {file_path} (track_id={track.track_id})")
        return track

    def query(
        self,
        query_path: str,
        max_results: int = 10,
        exclude_self: bool = True,
        ranking_mode: str = "combined",
        alpha: Optional[float] = None,
        use_vibe_retrieval: Optional[bool] = None,
    ) -> QueryResult:
        """
        Find similar tracks in the library.

        Pipeline:
        1. Process query audio (segment, extract, fingerprint, dynamic)
        2. Level 1: Find candidates via fingerprint + vibe matching
        3. Level 2: Score candidates via two-pass MNN + offset lanes
        4. Aggregate with three-view similarity
        5. Rank by chosen mode

        Args:
            query_path: Path to query audio file
            max_results: Maximum number of results to return
            exclude_self: Exclude the query file if it's in the library
            ranking_mode: How to rank results - "static", "dynamic", or "combined"
            alpha: Override for static weight in combined score (default uses engine's alpha)
            use_vibe_retrieval: Override for whether to use vibe lane (default uses engine's setting)

        Returns:
            QueryResult with ranked similar tracks and evidence
        """
        start_time = time.time()
        query_path = str(Path(query_path).resolve())
        logger.info(f"Query: {query_path} (ranking={ranking_mode})")

        # Use provided or default alpha
        effective_alpha = alpha if alpha is not None else self._alpha
        effective_vibe = use_vibe_retrieval if use_vibe_retrieval is not None else self._enable_vibe_retrieval

        # Process query audio
        y, sr, query_duration = load_audio(query_path)
        segments_info, _ = segment_audio(y, sr)
        frame_features, segment_features_list = extract_base_segment_features(y, sr, segments_info)
        segment_boundaries = [(s.start_sec, s.end_sec) for s in segments_info]
        query_fingerprints = fingerprint_audio(y, sr, segment_boundaries)

        # Get non-silent segments
        non_silent_indices = [i for i, s in enumerate(segments_info) if not s.is_silent]
        query_segments_non_silent = [segments_info[i] for i in non_silent_indices]
        query_features_non_silent = [segment_features_list[i] for i in non_silent_indices]
        query_fps_non_silent = [query_fingerprints[i] for i in non_silent_indices]

        logger.debug(f"Query: {len(segments_info)} segments, {len(non_silent_indices)} non-silent")

        # Extract dynamic embeddings for query
        query_dynamic_embeddings: List[DynamicEmbedding] = []
        for i, seg_info in enumerate(query_segments_non_silent):
            start_sample = int(seg_info.start_sec * sr)
            end_sample = int(seg_info.end_sec * sr)
            segment_audio_data = y[start_sample:end_sample]

            try:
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
            except Exception as e:
                logger.warning(f"Failed to extract dynamic features for query segment {i}: {e}")

        # Generate query vibe descriptor (for vibe lane retrieval)
        query_vibe_descriptor: Optional[TrackVibeDescriptor] = None
        if query_dynamic_embeddings:
            query_vibe_descriptor = generate_track_vibe_descriptor(
                track_id="query",
                dynamic_embeddings=query_dynamic_embeddings,
            )

        # Build exclude set
        exclude_track_ids: Set[str] = set()
        if exclude_self:
            file_hash = compute_file_hash(query_path)
            existing = self.storage.get_track_by_hash(file_hash)
            if existing:
                exclude_track_ids.add(existing.track_id)
                logger.debug(f"Excluding self: track_id={existing.track_id}")

        # Level 1: Candidate retrieval
        level1_constellation_start = time.time()

        constellation_candidates = []
        vibe_candidates = []
        all_candidates: List[CandidateResult] = []

        if effective_vibe and self.combined_retriever and query_vibe_descriptor:
            # Combined retrieval from both lanes
            constellation_candidates, vibe_candidates, all_candidates = (
                self.combined_retriever.find_candidates_combined(
                    query_fingerprints=query_fps_non_silent,
                    query_vibe_descriptor=query_vibe_descriptor,
                    exclude_track_ids=exclude_track_ids,
                    max_candidates_per_lane=MAX_CANDIDATES_PER_QUERY,
                )
            )
        else:
            # Constellation-only retrieval
            all_candidates = self.retriever.find_candidates(
                query_fingerprints=query_fps_non_silent,
                exclude_track_ids=exclude_track_ids,
                max_candidates=MAX_CANDIDATES_PER_QUERY,
            )
            constellation_candidates = all_candidates

        level1_constellation_time = time.time() - level1_constellation_start

        total_hash_matches = sum(c.hash_matches for c in constellation_candidates)
        logger.debug(
            f"Level 1: {len(constellation_candidates)} constellation, "
            f"{len(vibe_candidates)} vibe, {len(all_candidates)} unique candidates"
        )

        # Level 2: Score each candidate with two-pass MNN
        level2_start = time.time()
        results: List[TrackSimilarityResult] = []

        # Build query embeddings with v2 features (done once, reused per candidate)
        query_embeddings = self._features_to_embeddings_v2(
            query_features_non_silent,
            query_segments_non_silent,
            "query",
            y, sr, frame_features,
        )

        # Log v2 feature population for query
        q_v2_count = sum(1 for e in query_embeddings if e.chroma_key_relative is not None)
        logger.debug(
            f"Query v2 features: {q_v2_count}/{len(query_embeddings)} segments populated"
        )

        # Build query fingerprint objects for literal similarity
        query_fp_objects: List[ConstellationFingerprint] = []
        for i, fp_data in enumerate(query_fps_non_silent):
            query_fp_objects.append(ConstellationFingerprint.create(
                segment_id=f"query_seg_{i}",
                track_id="query",
                hashes=fp_data,
                version=FINGERPRINT_VERSION,
            ))

        # Build query harmony embeddings at all scales
        query_harmony_embeddings: List[HarmonyEmbedding] = []
        for window_sec in HARMONY_WINDOW_SIZES_SEC:
            if window_sec == BASE_SEGMENT_SEC:
                # 2s: one per non-silent segment
                for i, seg_info in enumerate(query_segments_non_silent):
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
                for start_idx in range(len(query_segments_non_silent) - n_base_segs + 1):
                    seg_info = query_segments_non_silent[start_idx]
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

        # Group query harmony embeddings by window size (scorer expects Dict[float, List])
        query_harmony_by_scale: Dict[float, List[HarmonyEmbedding]] = defaultdict(list)
        for he in query_harmony_embeddings:
            query_harmony_by_scale[he.window_size_sec].append(he)

        # Track candidate data for potential fallback computation
        candidate_data_for_fallback: List[Dict[str, Any]] = []

        for candidate in all_candidates:
            track = self.storage.get_track(candidate.track_id)
            if not track:
                continue

            # Get candidate segments and embeddings
            cand_segments = self.storage.get_non_silent_segments_for_track(candidate.track_id)
            cand_embeddings = self.storage.get_embeddings_for_track(candidate.track_id)

            # Filter to non-silent embeddings (match segments)
            cand_segment_ids = {s.segment_id for s in cand_segments}
            cand_embeddings = [e for e in cand_embeddings if e.segment_id in cand_segment_ids]

            # Get dynamic embeddings for candidate
            cand_dynamic_embeddings = self.storage.get_dynamic_embeddings_for_track(candidate.track_id)
            cand_dynamic_embeddings = [
                e for e in cand_dynamic_embeddings if e.segment_id in cand_segment_ids
            ]

            # Get candidate fingerprints and harmony embeddings for v2 scoring
            cand_fingerprints = self.storage.get_fingerprints_for_track(candidate.track_id)
            cand_fingerprints = [
                f for f in cand_fingerprints if f.segment_id in cand_segment_ids
            ]
            cand_harmony_list = self.storage.get_harmony_embeddings_for_track(
                candidate.track_id
            )
            # Group candidate harmony by window size
            cand_harmony_by_scale: Dict[float, List[HarmonyEmbedding]] = defaultdict(list)
            for he in cand_harmony_list:
                cand_harmony_by_scale[he.window_size_sec].append(he)

            # Score with two-pass MNN
            scoring_result = self.scorer.score_candidate(
                query_segments=self._segments_info_to_segments(query_segments_non_silent, "query"),
                query_embeddings=query_embeddings,
                candidate_segments=cand_segments,
                candidate_embeddings=cand_embeddings,
                candidate_track_id=candidate.track_id,
                query_dynamic_embeddings=query_dynamic_embeddings if query_dynamic_embeddings else None,
                candidate_dynamic_embeddings=cand_dynamic_embeddings if cand_dynamic_embeddings else None,
                query_fingerprints=query_fp_objects if query_fp_objects else None,
                candidate_fingerprints=cand_fingerprints if cand_fingerprints else None,
                query_harmony_embeddings=dict(query_harmony_by_scale) if query_harmony_by_scale else None,
                candidate_harmony_embeddings=dict(cand_harmony_by_scale) if cand_harmony_by_scale else None,
            )

            # Aggregate with three-view similarity
            result = self.aggregator.aggregate(
                query_duration_sec=query_duration,
                candidate_track=track,
                scoring_result=scoring_result,
            )

            # Add retrieval lane info
            result.retrieval_lanes = candidate.debug.get("retrieval_lanes", ["constellation"])
            result.debug["level1_hash_matches"] = candidate.hash_matches
            result.debug["level1_matched_segments"] = len(candidate.matched_segments)

            results.append(result)

            # Save data for potential fallback
            candidate_data_for_fallback.append({
                "embeddings": cand_embeddings,
                "fingerprints": cand_fingerprints,
            })

        # =================================================================
        # STATIC FALLBACK: If any candidate has static_aligned==0 or
        # 0 structural matches, compute fallback for ALL candidates.
        # =================================================================
        fallback_needed = any(
            r.overall_static_similarity == 0.0 or len(r.structural_matches) == 0
            for r in results
        )

        if fallback_needed and results:
            logger.info(
                "Static fallback triggered: computing track-level materials similarity"
            )
            # Build query summary
            query_summary = build_track_static_summary_v2(
                query_embeddings, query_fp_objects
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
            logger.debug(
                f"Fallback computed for {len(results)} candidates"
            )

        level2_time = time.time() - level2_start
        total_time = time.time() - start_time

        # Sort by chosen ranking mode
        if ranking_mode == "static":
            results.sort(key=lambda r: -(r.overall_static_similarity or r.overall_similarity or 0.0))
        elif ranking_mode == "dynamic":
            results.sort(key=lambda r: -(r.overall_dynamic_similarity or 0.0))
        else:  # combined (default)
            results.sort(key=lambda r: -(r.overall_combined_similarity or r.overall_similarity or 0.0))

        results = results[:max_results]

        logger.info(f"Query complete: {len(results)} results in {total_time:.3f}s")

        return QueryResult(
            query_track_path=query_path,
            query_duration_sec=round(query_duration, 3),
            query_n_segments=len(segments_info),
            ranking_mode=ranking_mode,
            static_weight_alpha=effective_alpha,
            similar_tracks=results,
            # Constellation lane stats
            constellation_candidates_found=len(constellation_candidates),
            constellation_hash_matches_total=total_hash_matches,
            l1_candidates_found=len(constellation_candidates),  # Legacy compat
            l1_hash_matches_total=total_hash_matches,  # Legacy compat
            # Vibe lane stats
            vibe_candidates_found=len(vibe_candidates),
            # Combined stats
            total_unique_candidates=len(all_candidates),
            # Timing
            level1_constellation_time_sec=round(level1_constellation_time, 4),
            level1_vibe_time_sec=0.0,  # Included in constellation time for combined retrieval
            level2_time_sec=round(level2_time, 4),
            l1_time_sec=round(level1_constellation_time, 4),  # Legacy compat
            l2_time_sec=round(level2_time, 4),  # Legacy compat
            total_time_sec=round(total_time, 4),
            debug={
                "query_non_silent_segments": len(non_silent_indices),
                "query_dynamic_embeddings": len(query_dynamic_embeddings),
                "ranking_mode": ranking_mode,
                "alpha": effective_alpha,
                "vibe_retrieval_enabled": effective_vibe,
                "retriever_stats": self.retriever.get_stats(),
                "scorer_stats": self.scorer.get_stats(),
            },
        )

    def _features_to_embeddings(
        self,
        features_list: List[SegmentFeatures],
        segments_info: List[BaseSegmentInfo],
        track_id: str,
    ) -> List[SegmentEmbedding]:
        """Convert SegmentFeatures to SegmentEmbedding objects (v1 only)."""
        embeddings = []
        for i, (feat, seg) in enumerate(zip(features_list, segments_info)):
            emb = SegmentEmbedding.create(
                segment_id=f"{track_id}_seg_{i}",
                track_id=track_id,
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
        return embeddings

    def _features_to_embeddings_v2(
        self,
        features_list: List[SegmentFeatures],
        segments_info: List[BaseSegmentInfo],
        track_id: str,
        y: np.ndarray,
        sr: int,
        frame_features: FrameLevelFeatures,
    ) -> List[SegmentEmbedding]:
        """Convert SegmentFeatures to SegmentEmbedding objects with v2 features."""
        embeddings = []
        for i, (feat, seg) in enumerate(zip(features_list, segments_info)):
            v2_extras: Dict[str, Any] = {}
            if not seg.is_silent:
                start_sample = int(seg.start_sec * sr)
                end_sample = int(seg.end_sec * sr)
                y_seg = y[start_sample:end_sample]
                try:
                    start_frame = int(seg.start_sec * sr / 512)
                    end_frame = int(seg.end_sec * sr / 512)
                    _, v2_extras = aggregate_v2_segment_features(
                        y_seg, sr, frame_features,
                        start_frame, end_frame,
                        seg.start_sec, seg.end_sec,
                    )
                except Exception as e:
                    logger.warning(
                        f"Failed v2 features for query seg {i}: {e}"
                    )

            emb = SegmentEmbedding.create(
                segment_id=f"{track_id}_seg_{i}",
                track_id=track_id,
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
            embeddings.append(emb)
        return embeddings

    def _segments_info_to_segments(
        self,
        segments_info: List[BaseSegmentInfo],
        track_id: str,
    ) -> List[Segment]:
        """Convert BaseSegmentInfo to Segment objects."""
        return [
            Segment(
                segment_id=f"{track_id}_seg_{i}",
                track_id=track_id,
                segment_index=seg.index,
                start_sec=seg.start_sec,
                end_sec=seg.end_sec,
                duration_sec=seg.end_sec - seg.start_sec,
                is_silent=seg.is_silent,
                rms_mean=seg.rms_mean,
                fingerprint_version=FINGERPRINT_VERSION,
                embedding_version=EMBEDDING_VERSION,
            )
            for i, seg in enumerate(segments_info)
        ]

    def get_library_stats(self) -> Dict[str, Any]:
        """Get library statistics."""
        return self.storage.get_library_stats()
