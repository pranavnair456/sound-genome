"""
Abstract retriever interface for Level 1 candidate selection.

This interface is swappable: BruteForce for local development,
ANN service (Pinecone/Milvus) for production scale.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Set


@dataclass
class CandidateResult:
    """A candidate track from Level 1 retrieval."""
    track_id: str
    hash_matches: int  # Number of matching hashes
    matched_segments: Set[str]  # Segment IDs that had hash matches
    confidence: float  # Normalized confidence score (0-1)
    debug: Dict[str, Any] = field(default_factory=dict)


class Retriever(ABC):
    """Abstract base class for Level 1 retrievers."""

    @abstractmethod
    def find_candidates(
        self,
        query_fingerprints: List[List[tuple]],  # List of (time_offset_ms, hash_value) per segment
        exclude_track_ids: Set[str] = None,
        max_candidates: int = 100,
    ) -> List[CandidateResult]:
        """
        Find candidate tracks that may match the query.

        Args:
            query_fingerprints: Fingerprints for each query segment
            exclude_track_ids: Track IDs to exclude (e.g., the query itself)
            max_candidates: Maximum number of candidates to return

        Returns:
            List of CandidateResult, sorted by confidence descending
        """
        pass

    @abstractmethod
    def get_stats(self) -> Dict[str, Any]:
        """Get retriever statistics."""
        pass
