"""
Vibe-based retriever for Level 1 candidate selection.

Uses track-level vibe descriptors (128-dim) for similarity-based retrieval.
This is the second lane for candidate retrieval, complementing constellation hashes.
"""

from typing import List, Dict, Any, Set
import numpy as np

from .base import Retriever, CandidateResult
from ..storage.base import StorageBackend
from ..core.models import TrackVibeDescriptor
from ..core.constants import MIN_VIBE_SIMILARITY_FOR_CANDIDATE, MAX_VIBE_CANDIDATES_PER_QUERY


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a < 1e-10 or norm_b < 1e-10:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


class VibeRetriever(Retriever):
    """
    Retriever that finds candidates based on vibe descriptor similarity.

    Uses brute-force comparison of 128-dim descriptors. Designed for
    interface compatibility with future ANN service replacement.
    """

    def __init__(self, storage: StorageBackend):
        """
        Initialize vibe retriever.

        Args:
            storage: Storage backend for descriptor lookups
        """
        self.storage = storage
        self._total_queries = 0
        self._total_candidates_found = 0

    def find_candidates(
        self,
        query_fingerprints: List[List[tuple]],
        exclude_track_ids: Set[str] = None,
        max_candidates: int = 100,
    ) -> List[CandidateResult]:
        """
        Note: This method signature is for Retriever ABC compatibility.
        For vibe retrieval, use find_candidates_by_descriptor instead.

        This returns empty list - use find_candidates_by_descriptor.
        """
        return []

    def find_candidates_by_descriptor(
        self,
        query_descriptor: TrackVibeDescriptor,
        exclude_track_ids: Set[str] = None,
        max_candidates: int = None,
    ) -> List[CandidateResult]:
        """
        Find candidate tracks by vibe descriptor similarity.

        Args:
            query_descriptor: Vibe descriptor for query track
            exclude_track_ids: Track IDs to exclude
            max_candidates: Maximum candidates to return

        Returns:
            List of CandidateResult sorted by confidence (similarity)
        """
        self._total_queries += 1
        exclude_track_ids = exclude_track_ids or set()
        max_candidates = max_candidates or MAX_VIBE_CANDIDATES_PER_QUERY

        # Get all stored vibe descriptors
        all_descriptors = self.storage.get_all_vibe_descriptors()

        # Compute similarity to each
        candidates = []
        query_vec = query_descriptor.descriptor

        for desc in all_descriptors:
            if desc.track_id in exclude_track_ids:
                continue

            similarity = cosine_similarity(query_vec, desc.descriptor)

            if similarity >= MIN_VIBE_SIMILARITY_FOR_CANDIDATE:
                candidates.append(CandidateResult(
                    track_id=desc.track_id,
                    hash_matches=0,  # Not applicable for vibe retrieval
                    matched_segments=set(),  # Will be filled in Level 2
                    confidence=similarity,
                    debug={
                        "vibe_similarity": similarity,
                        "retrieval_lane": "vibe",
                    },
                ))

        # Sort by similarity (descending)
        candidates.sort(key=lambda c: -c.confidence)
        candidates = candidates[:max_candidates]

        self._total_candidates_found += len(candidates)

        return candidates

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_queries": self._total_queries,
            "total_candidates_found": self._total_candidates_found,
            "avg_candidates_per_query": (
                self._total_candidates_found / max(1, self._total_queries)
            ),
        }


class CombinedRetriever(Retriever):
    """
    Combined retriever that merges candidates from constellation and vibe lanes.

    Implements the Retriever ABC and delegates to both sub-retrievers.
    Annotates each candidate with its source lane(s).
    """

    def __init__(
        self,
        constellation_retriever: Retriever,
        vibe_retriever: VibeRetriever,
    ):
        """
        Initialize combined retriever.

        Args:
            constellation_retriever: Hash-based retriever for structural matches
            vibe_retriever: Descriptor-based retriever for vibe matches
        """
        self.constellation_retriever = constellation_retriever
        self.vibe_retriever = vibe_retriever
        self._total_queries = 0

    def find_candidates(
        self,
        query_fingerprints: List[List[tuple]],
        exclude_track_ids: Set[str] = None,
        max_candidates: int = 100,
    ) -> List[CandidateResult]:
        """
        Find candidates using constellation lane only.

        For combined retrieval with vibe lane, use find_candidates_combined.
        """
        return self.constellation_retriever.find_candidates(
            query_fingerprints=query_fingerprints,
            exclude_track_ids=exclude_track_ids,
            max_candidates=max_candidates,
        )

    def find_candidates_combined(
        self,
        query_fingerprints: List[List[tuple]],
        query_vibe_descriptor: TrackVibeDescriptor,
        exclude_track_ids: Set[str] = None,
        max_candidates_per_lane: int = 100,
    ) -> tuple:
        """
        Find candidates from both lanes.

        Args:
            query_fingerprints: Constellation fingerprints for query
            query_vibe_descriptor: Vibe descriptor for query
            exclude_track_ids: Track IDs to exclude
            max_candidates_per_lane: Max candidates per lane

        Returns:
            (constellation_candidates, vibe_candidates, merged_candidates)

            merged_candidates is the union with source lane annotations.
            Tracks found by both lanes have both sources listed.
        """
        self._total_queries += 1
        exclude_track_ids = exclude_track_ids or set()

        # Get candidates from constellation lane
        constellation_candidates = self.constellation_retriever.find_candidates(
            query_fingerprints=query_fingerprints,
            exclude_track_ids=exclude_track_ids,
            max_candidates=max_candidates_per_lane,
        )

        # Add source annotation
        for c in constellation_candidates:
            c.debug["retrieval_lane"] = "constellation"

        # Get candidates from vibe lane
        vibe_candidates = self.vibe_retriever.find_candidates_by_descriptor(
            query_descriptor=query_vibe_descriptor,
            exclude_track_ids=exclude_track_ids,
            max_candidates=max_candidates_per_lane,
        )

        # Merge candidates
        merged: Dict[str, CandidateResult] = {}

        # Add constellation candidates
        for c in constellation_candidates:
            merged[c.track_id] = CandidateResult(
                track_id=c.track_id,
                hash_matches=c.hash_matches,
                matched_segments=c.matched_segments,
                confidence=c.confidence,
                debug={
                    "retrieval_lanes": ["constellation"],
                    "constellation_hash_matches": c.hash_matches,
                    "constellation_confidence": c.confidence,
                },
            )

        # Add/merge vibe candidates
        for c in vibe_candidates:
            if c.track_id in merged:
                # Track found by both lanes
                existing = merged[c.track_id]
                existing.debug["retrieval_lanes"].append("vibe")
                existing.debug["vibe_similarity"] = c.debug.get("vibe_similarity", 0)
                # Combine confidence (take max for ranking purposes)
                existing.confidence = max(existing.confidence, c.confidence)
            else:
                merged[c.track_id] = CandidateResult(
                    track_id=c.track_id,
                    hash_matches=0,
                    matched_segments=set(),
                    confidence=c.confidence,
                    debug={
                        "retrieval_lanes": ["vibe"],
                        "vibe_similarity": c.debug.get("vibe_similarity", 0),
                    },
                )

        # Sort merged by confidence
        merged_list = list(merged.values())
        merged_list.sort(key=lambda c: -c.confidence)

        return constellation_candidates, vibe_candidates, merged_list

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_queries": self._total_queries,
            "constellation_stats": self.constellation_retriever.get_stats(),
            "vibe_stats": self.vibe_retriever.get_stats(),
        }
