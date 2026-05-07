"""
Abstract storage backend interface.

This interface defines the contract that all storage backends must implement.
The interface is designed to be swappable: SQLite for local development,
Postgres/ScyllaDB for production scale.
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any, Tuple

from ..core.models import (
    Track,
    Segment,
    ConstellationFingerprint,
    SegmentEmbedding,
    DynamicEmbedding,
    TrackVibeDescriptor,
    HarmonyEmbedding,
)


class StorageBackend(ABC):
    """Abstract base class for storage backends."""

    # =========================================================================
    # TRACK OPERATIONS
    # =========================================================================

    @abstractmethod
    def insert_track(self, track: Track) -> None:
        """Insert a new track."""
        pass

    @abstractmethod
    def get_track(self, track_id: str) -> Optional[Track]:
        """Get a track by ID."""
        pass

    @abstractmethod
    def get_track_by_hash(self, file_hash: str) -> Optional[Track]:
        """Get a track by file hash (for duplicate detection)."""
        pass

    @abstractmethod
    def get_all_tracks(self) -> List[Track]:
        """Get all tracks in the library."""
        pass

    @abstractmethod
    def delete_track(self, track_id: str) -> None:
        """Delete a track and all associated data."""
        pass

    # =========================================================================
    # SEGMENT OPERATIONS
    # =========================================================================

    @abstractmethod
    def insert_segments(self, segments: List[Segment]) -> None:
        """Insert segments for a track (batch)."""
        pass

    @abstractmethod
    def get_segments_for_track(self, track_id: str) -> List[Segment]:
        """Get all segments for a track, ordered by index."""
        pass

    @abstractmethod
    def get_segment(self, segment_id: str) -> Optional[Segment]:
        """Get a segment by ID."""
        pass

    @abstractmethod
    def get_non_silent_segments_for_track(self, track_id: str) -> List[Segment]:
        """Get non-silent segments for a track."""
        pass

    # =========================================================================
    # FINGERPRINT OPERATIONS
    # =========================================================================

    @abstractmethod
    def insert_fingerprints(self, fingerprints: List[ConstellationFingerprint]) -> None:
        """Insert fingerprints for segments (batch)."""
        pass

    @abstractmethod
    def get_fingerprint_for_segment(self, segment_id: str) -> Optional[ConstellationFingerprint]:
        """Get fingerprint for a segment."""
        pass

    @abstractmethod
    def get_fingerprints_for_track(self, track_id: str) -> List[ConstellationFingerprint]:
        """Get all fingerprints for a track."""
        pass

    # =========================================================================
    # HASH INDEX OPERATIONS (for Level 1 retrieval)
    # =========================================================================

    @abstractmethod
    def index_hashes(self, fingerprints: List[ConstellationFingerprint]) -> None:
        """Index fingerprint hashes for fast lookup."""
        pass

    @abstractmethod
    def lookup_hash(self, hash_value: int) -> List[Tuple[str, str, int]]:
        """
        Lookup a hash value.

        Returns:
            List of (track_id, segment_id, time_offset_ms)
        """
        pass

    @abstractmethod
    def lookup_hashes_batch(self, hash_values: List[int]) -> Dict[int, List[Tuple[str, str, int]]]:
        """
        Lookup multiple hash values (batch).

        Returns:
            Dict mapping hash_value -> list of (track_id, segment_id, time_offset_ms)
        """
        pass

    # =========================================================================
    # EMBEDDING OPERATIONS
    # =========================================================================

    @abstractmethod
    def insert_embeddings(self, embeddings: List[SegmentEmbedding]) -> None:
        """Insert embeddings for segments (batch)."""
        pass

    @abstractmethod
    def get_embedding_for_segment(self, segment_id: str) -> Optional[SegmentEmbedding]:
        """Get embedding for a segment."""
        pass

    @abstractmethod
    def get_embeddings_for_track(self, track_id: str) -> List[SegmentEmbedding]:
        """Get all embeddings for a track, ordered by segment index."""
        pass

    @abstractmethod
    def get_embeddings_for_segments(self, segment_ids: List[str]) -> Dict[str, SegmentEmbedding]:
        """Get embeddings for multiple segments (batch)."""
        pass

    # =========================================================================
    # DYNAMIC EMBEDDING OPERATIONS
    # =========================================================================

    @abstractmethod
    def insert_dynamic_embeddings(self, embeddings: List[DynamicEmbedding]) -> None:
        """Insert dynamic embeddings for segments (batch)."""
        pass

    @abstractmethod
    def get_dynamic_embedding_for_segment(self, segment_id: str) -> Optional[DynamicEmbedding]:
        """Get dynamic embedding for a segment."""
        pass

    @abstractmethod
    def get_dynamic_embeddings_for_track(self, track_id: str) -> List[DynamicEmbedding]:
        """Get all dynamic embeddings for a track, ordered by segment index."""
        pass

    @abstractmethod
    def get_dynamic_embeddings_for_segments(self, segment_ids: List[str]) -> Dict[str, DynamicEmbedding]:
        """Get dynamic embeddings for multiple segments (batch)."""
        pass

    # =========================================================================
    # HARMONY EMBEDDING OPERATIONS
    # =========================================================================

    @abstractmethod
    def insert_harmony_embeddings(self, embeddings: List[HarmonyEmbedding]) -> None:
        """Insert harmony embeddings for segments (batch)."""
        pass

    @abstractmethod
    def get_harmony_embeddings_for_track(
        self, track_id: str, window_size_sec: Optional[float] = None
    ) -> List[HarmonyEmbedding]:
        """Get harmony embeddings for a track, optionally filtered by window size."""
        pass

    @abstractmethod
    def get_harmony_embeddings_for_segment(self, segment_id: str) -> List[HarmonyEmbedding]:
        """Get all harmony embeddings for a segment (all scales)."""
        pass

    # =========================================================================
    # VIBE DESCRIPTOR OPERATIONS
    # =========================================================================

    @abstractmethod
    def insert_vibe_descriptor(self, descriptor: TrackVibeDescriptor) -> None:
        """Insert vibe descriptor for a track."""
        pass

    @abstractmethod
    def get_vibe_descriptor(self, track_id: str) -> Optional[TrackVibeDescriptor]:
        """Get vibe descriptor for a track."""
        pass

    @abstractmethod
    def get_all_vibe_descriptors(self) -> List[TrackVibeDescriptor]:
        """Get all vibe descriptors in the library."""
        pass

    # =========================================================================
    # UTILITY OPERATIONS
    # =========================================================================

    @abstractmethod
    def get_library_stats(self) -> Dict[str, Any]:
        """Get statistics about the library."""
        pass

    @abstractmethod
    def close(self) -> None:
        """Close the storage connection."""
        pass
