"""
Brute-force retriever using hash index lookup.

This is the local development implementation. For production scale,
swap with an ANN service implementation that uses the same interface.
"""

from collections import defaultdict
from typing import List, Dict, Any, Set

from .base import Retriever, CandidateResult
from ..storage.base import StorageBackend
from ..core.constants import MIN_HASH_MATCHES_FOR_CANDIDATE


class BruteForceRetriever(Retriever):
    """
    Brute-force retriever using SQLite hash index.

    For each query hash, looks up all matching entries in the hash index
    and accumulates match counts per track.
    """

    def __init__(self, storage: StorageBackend):
        """
        Initialize retriever.

        Args:
            storage: Storage backend for hash lookups
        """
        self.storage = storage
        self._total_queries = 0
        self._total_hash_lookups = 0
        self._total_candidates_found = 0

    def find_candidates(
        self,
        query_fingerprints: List[List[tuple]],
        exclude_track_ids: Set[str] = None,
        max_candidates: int = 100,
    ) -> List[CandidateResult]:
        """
        Find candidate tracks by looking up query hashes in the index.

        Algorithm:
        1. Collect all unique hashes from query fingerprints
        2. Batch lookup hashes in index
        3. Accumulate match counts per track
        4. Filter by minimum match threshold
        5. Return top candidates sorted by match count

        Args:
            query_fingerprints: List of fingerprints (one per query segment)
            exclude_track_ids: Track IDs to exclude
            max_candidates: Maximum candidates to return

        Returns:
            List of CandidateResult sorted by confidence
        """
        self._total_queries += 1
        exclude_track_ids = exclude_track_ids or set()

        # Collect all query hashes
        all_hashes = set()
        for fp in query_fingerprints:
            for _, hash_value in fp:
                all_hashes.add(hash_value)

        if not all_hashes:
            return []

        self._total_hash_lookups += len(all_hashes)

        # Batch lookup
        hash_list = list(all_hashes)
        matches = self.storage.lookup_hashes_batch(hash_list)

        # Accumulate per-track statistics
        track_stats: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
            "hash_matches": 0,
            "matched_segments": set(),
            "time_offsets": [],
        })

        for hash_value, hits in matches.items():
            for track_id, segment_id, time_offset_ms in hits:
                if track_id in exclude_track_ids:
                    continue

                stats = track_stats[track_id]
                stats["hash_matches"] += 1
                stats["matched_segments"].add(segment_id)
                stats["time_offsets"].append(time_offset_ms)

        # Filter by minimum threshold and build results
        candidates = []
        for track_id, stats in track_stats.items():
            if stats["hash_matches"] < MIN_HASH_MATCHES_FOR_CANDIDATE:
                continue

            # Confidence based on hash matches (simple heuristic)
            # More sophisticated: use time coherence analysis
            confidence = min(1.0, stats["hash_matches"] / 100.0)

            candidates.append(CandidateResult(
                track_id=track_id,
                hash_matches=stats["hash_matches"],
                matched_segments=stats["matched_segments"],
                confidence=confidence,
                debug={
                    "n_unique_time_offsets": len(set(stats["time_offsets"])),
                },
            ))

        # Sort by hash matches (descending)
        candidates.sort(key=lambda c: -c.hash_matches)

        # Limit results
        candidates = candidates[:max_candidates]
        self._total_candidates_found += len(candidates)

        return candidates

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_queries": self._total_queries,
            "total_hash_lookups": self._total_hash_lookups,
            "total_candidates_found": self._total_candidates_found,
            "avg_candidates_per_query": (
                self._total_candidates_found / max(1, self._total_queries)
            ),
        }
