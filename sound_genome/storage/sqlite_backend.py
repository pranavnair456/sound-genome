"""
SQLite storage backend for local development.

Schema designed to map directly to Postgres for production.
Embeddings stored as compressed numpy arrays in BLOBs.
"""

import sqlite3
import zlib
import io
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple
from datetime import datetime

import numpy as np

from .base import StorageBackend
from ..core.models import (
    Track,
    Segment,
    ConstellationFingerprint,
    SegmentEmbedding,
    DynamicEmbedding,
    TrackVibeDescriptor,
    HarmonyEmbedding,
)


def _serialize_array(arr: np.ndarray) -> bytes:
    """Serialize numpy array to compressed bytes."""
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return zlib.compress(buf.getvalue())


def _deserialize_array(data: bytes) -> np.ndarray:
    """Deserialize compressed bytes to numpy array."""
    buf = io.BytesIO(zlib.decompress(data))
    return np.load(buf, allow_pickle=False)


def _serialize_hashes(hashes: List[Tuple[int, int]]) -> bytes:
    """Serialize hash list to compressed bytes."""
    arr = np.array(hashes, dtype=np.int64)
    return _serialize_array(arr)


def _deserialize_hashes(data: bytes) -> List[Tuple[int, int]]:
    """Deserialize compressed bytes to hash list."""
    arr = _deserialize_array(data)
    return [(int(row[0]), int(row[1])) for row in arr]


class SQLiteStorage(StorageBackend):
    """SQLite implementation of storage backend."""

    def __init__(self, db_path: str):
        """
        Initialize SQLite storage.

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        """Create database tables if they don't exist."""
        cursor = self.conn.cursor()

        # Tracks table (with dynamic embedding and vibe descriptor versions)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS tracks (
                track_id TEXT PRIMARY KEY,
                file_path TEXT NOT NULL,
                file_hash TEXT NOT NULL UNIQUE,
                duration_sec REAL NOT NULL,
                sample_rate INTEGER NOT NULL,
                n_segments INTEGER NOT NULL,
                fingerprint_version TEXT NOT NULL,
                embedding_version TEXT NOT NULL,
                dynamic_embedding_version TEXT,
                vibe_descriptor_version TEXT,
                ingested_at TEXT NOT NULL,
                metadata TEXT
            )
        """)

        # Migration: add new columns to existing tracks table if missing
        try:
            cursor.execute("ALTER TABLE tracks ADD COLUMN dynamic_embedding_version TEXT")
        except sqlite3.OperationalError:
            pass  # Column already exists

        try:
            cursor.execute("ALTER TABLE tracks ADD COLUMN vibe_descriptor_version TEXT")
        except sqlite3.OperationalError:
            pass  # Column already exists

        # Segments table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS segments (
                segment_id TEXT PRIMARY KEY,
                track_id TEXT NOT NULL,
                segment_index INTEGER NOT NULL,
                start_sec REAL NOT NULL,
                end_sec REAL NOT NULL,
                duration_sec REAL NOT NULL,
                is_silent INTEGER NOT NULL,
                rms_mean REAL NOT NULL,
                fingerprint_version TEXT NOT NULL,
                embedding_version TEXT NOT NULL,
                FOREIGN KEY (track_id) REFERENCES tracks(track_id) ON DELETE CASCADE
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_segments_track ON segments(track_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_segments_track_index ON segments(track_id, segment_index)")

        # Fingerprints table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS fingerprints (
                fingerprint_id TEXT PRIMARY KEY,
                segment_id TEXT NOT NULL UNIQUE,
                track_id TEXT NOT NULL,
                hashes BLOB NOT NULL,
                version TEXT NOT NULL,
                FOREIGN KEY (segment_id) REFERENCES segments(segment_id) ON DELETE CASCADE,
                FOREIGN KEY (track_id) REFERENCES tracks(track_id) ON DELETE CASCADE
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_fingerprints_track ON fingerprints(track_id)")

        # Hash index table (for Level 1 retrieval)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS hash_index (
                hash_value INTEGER NOT NULL,
                track_id TEXT NOT NULL,
                segment_id TEXT NOT NULL,
                time_offset_ms INTEGER NOT NULL,
                FOREIGN KEY (track_id) REFERENCES tracks(track_id) ON DELETE CASCADE,
                FOREIGN KEY (segment_id) REFERENCES segments(segment_id) ON DELETE CASCADE
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_hash_value ON hash_index(hash_value)")

        # Embeddings table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS embeddings (
                embedding_id TEXT PRIMARY KEY,
                segment_id TEXT NOT NULL UNIQUE,
                track_id TEXT NOT NULL,
                version TEXT NOT NULL,
                chroma_mean BLOB NOT NULL,
                chroma_std BLOB NOT NULL,
                tempo REAL NOT NULL,
                onset_rate REAL NOT NULL,
                rhythm_fingerprint BLOB NOT NULL,
                rms_mean REAL NOT NULL,
                rms_std REAL NOT NULL,
                dynamic_range REAL NOT NULL,
                energy_envelope BLOB NOT NULL,
                spectral_centroid_mean REAL NOT NULL,
                spectral_centroid_std REAL NOT NULL,
                spectral_bandwidth_mean REAL NOT NULL,
                spectral_bandwidth_std REAL NOT NULL,
                spectral_flatness_mean REAL NOT NULL,
                spectral_flatness_std REAL NOT NULL,
                mfcc_mean BLOB NOT NULL,
                mfcc_std BLOB NOT NULL,
                FOREIGN KEY (segment_id) REFERENCES segments(segment_id) ON DELETE CASCADE,
                FOREIGN KEY (track_id) REFERENCES tracks(track_id) ON DELETE CASCADE
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_embeddings_track ON embeddings(track_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_embeddings_segment ON embeddings(segment_id)")

        # Dynamic embeddings table (stores time-evolving features)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS dynamic_embeddings (
                dynamic_id TEXT PRIMARY KEY,
                segment_id TEXT NOT NULL,
                track_id TEXT NOT NULL,
                version TEXT NOT NULL,
                window_size_sec REAL NOT NULL,
                energy_trajectory BLOB NOT NULL,
                brightness_trajectory BLOB NOT NULL,
                onset_density_trajectory BLOB NOT NULL,
                chroma_flux_trajectory BLOB NOT NULL,
                band_onset_low BLOB NOT NULL,
                band_onset_low_mid BLOB NOT NULL,
                band_onset_high_mid BLOB NOT NULL,
                band_onset_high BLOB NOT NULL,
                syncopation_ratio REAL NOT NULL,
                syncopation_phase REAL NOT NULL,
                swing_median REAL NOT NULL,
                swing_iqr REAL NOT NULL,
                energy_brightness_coupling REAL NOT NULL,
                onset_energy_coupling REAL NOT NULL,
                estimated_tempo REAL NOT NULL,
                tempo_confidence REAL NOT NULL,
                FOREIGN KEY (segment_id) REFERENCES segments(segment_id) ON DELETE CASCADE,
                FOREIGN KEY (track_id) REFERENCES tracks(track_id) ON DELETE CASCADE
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_dynamic_track ON dynamic_embeddings(track_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_dynamic_segment ON dynamic_embeddings(segment_id)")
        cursor.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_dynamic_segment_window ON dynamic_embeddings(segment_id, window_size_sec)")

        # Vibe descriptors table (128-dim per-track descriptors for Level 1 vibe retrieval)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS vibe_descriptors (
                descriptor_id TEXT PRIMARY KEY,
                track_id TEXT NOT NULL UNIQUE,
                version TEXT NOT NULL,
                descriptor BLOB NOT NULL,
                energy_arc_summary BLOB NOT NULL,
                brightness_arc_summary BLOB NOT NULL,
                onset_arc_summary BLOB NOT NULL,
                pitch_motion_summary BLOB NOT NULL,
                groove_summary BLOB NOT NULL,
                coupling_summary BLOB NOT NULL,
                tempo_summary BLOB NOT NULL,
                FOREIGN KEY (track_id) REFERENCES tracks(track_id) ON DELETE CASCADE
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_vibe_track ON vibe_descriptors(track_id)")

        # Migration: add v2 embedding columns to existing embeddings table
        v2_columns = [
            ("key_index", "INTEGER"),
            ("key_confidence", "REAL"),
            ("chroma_key_relative", "BLOB"),
            ("chroma_flux_mean", "REAL"),
            ("chroma_flux_std", "REAL"),
            ("tonnetz_mean", "BLOB"),
            ("vocal_presence", "REAL"),
            ("vocal_timbre_embedding", "BLOB"),
            ("band_timbre_low", "BLOB"),
            ("band_timbre_mid", "BLOB"),
            ("band_timbre_high", "BLOB"),
            ("harmonic_ratio", "REAL"),
        ]
        for col_name, col_type in v2_columns:
            try:
                cursor.execute(f"ALTER TABLE embeddings ADD COLUMN {col_name} {col_type}")
            except sqlite3.OperationalError:
                pass  # Column already exists

        # Harmony embeddings table (multi-scale harmony features)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS harmony_embeddings (
                harmony_id TEXT PRIMARY KEY,
                segment_id TEXT NOT NULL,
                track_id TEXT NOT NULL,
                version TEXT NOT NULL,
                window_size_sec REAL NOT NULL,
                key_index INTEGER NOT NULL,
                key_confidence REAL NOT NULL,
                chroma_key_relative BLOB NOT NULL,
                tonnetz_mean BLOB NOT NULL,
                chroma_flux_mean REAL NOT NULL,
                chroma_flux_std REAL NOT NULL,
                FOREIGN KEY (segment_id) REFERENCES segments(segment_id) ON DELETE CASCADE,
                FOREIGN KEY (track_id) REFERENCES tracks(track_id) ON DELETE CASCADE
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_harmony_track ON harmony_embeddings(track_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_harmony_segment ON harmony_embeddings(segment_id)")
        cursor.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_harmony_segment_window ON harmony_embeddings(segment_id, window_size_sec)")

        self.conn.commit()

    # =========================================================================
    # TRACK OPERATIONS
    # =========================================================================

    def insert_track(self, track: Track) -> None:
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT INTO tracks (
                track_id, file_path, file_hash, duration_sec, sample_rate,
                n_segments, fingerprint_version, embedding_version,
                dynamic_embedding_version, vibe_descriptor_version,
                ingested_at, metadata
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            track.track_id, track.file_path, track.file_hash, track.duration_sec,
            track.sample_rate, track.n_segments, track.fingerprint_version,
            track.embedding_version, track.dynamic_embedding_version,
            track.vibe_descriptor_version, track.ingested_at.isoformat(),
            str(track.metadata) if track.metadata else None
        ))
        self.conn.commit()

    def get_track(self, track_id: str) -> Optional[Track]:
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM tracks WHERE track_id = ?", (track_id,))
        row = cursor.fetchone()
        if row is None:
            return None
        return self._row_to_track(row)

    def get_track_by_hash(self, file_hash: str) -> Optional[Track]:
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM tracks WHERE file_hash = ?", (file_hash,))
        row = cursor.fetchone()
        if row is None:
            return None
        return self._row_to_track(row)

    def get_all_tracks(self) -> List[Track]:
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM tracks ORDER BY ingested_at")
        return [self._row_to_track(row) for row in cursor.fetchall()]

    def delete_track(self, track_id: str) -> None:
        cursor = self.conn.cursor()
        # Delete all associated data
        cursor.execute("DELETE FROM hash_index WHERE track_id = ?", (track_id,))
        cursor.execute("DELETE FROM embeddings WHERE track_id = ?", (track_id,))
        cursor.execute("DELETE FROM dynamic_embeddings WHERE track_id = ?", (track_id,))
        cursor.execute("DELETE FROM harmony_embeddings WHERE track_id = ?", (track_id,))
        cursor.execute("DELETE FROM vibe_descriptors WHERE track_id = ?", (track_id,))
        cursor.execute("DELETE FROM fingerprints WHERE track_id = ?", (track_id,))
        cursor.execute("DELETE FROM segments WHERE track_id = ?", (track_id,))
        cursor.execute("DELETE FROM tracks WHERE track_id = ?", (track_id,))
        self.conn.commit()

    def _row_to_track(self, row: sqlite3.Row) -> Track:
        # Handle migration: old tracks may not have dynamic_embedding_version or vibe_descriptor_version
        dynamic_version = row["dynamic_embedding_version"] if "dynamic_embedding_version" in row.keys() else None
        vibe_version = row["vibe_descriptor_version"] if "vibe_descriptor_version" in row.keys() else None

        return Track(
            track_id=row["track_id"],
            file_path=row["file_path"],
            file_hash=row["file_hash"],
            duration_sec=row["duration_sec"],
            sample_rate=row["sample_rate"],
            n_segments=row["n_segments"],
            fingerprint_version=row["fingerprint_version"],
            embedding_version=row["embedding_version"],
            dynamic_embedding_version=dynamic_version or "",
            vibe_descriptor_version=vibe_version or "",
            ingested_at=datetime.fromisoformat(row["ingested_at"]),
            metadata=eval(row["metadata"]) if row["metadata"] else {},
        )

    # =========================================================================
    # SEGMENT OPERATIONS
    # =========================================================================

    def insert_segments(self, segments: List[Segment]) -> None:
        cursor = self.conn.cursor()
        cursor.executemany("""
            INSERT INTO segments (
                segment_id, track_id, segment_index, start_sec, end_sec,
                duration_sec, is_silent, rms_mean, fingerprint_version, embedding_version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, [(
            s.segment_id, s.track_id, s.segment_index, s.start_sec, s.end_sec,
            s.duration_sec, int(s.is_silent), s.rms_mean,
            s.fingerprint_version, s.embedding_version
        ) for s in segments])
        self.conn.commit()

    def get_segments_for_track(self, track_id: str) -> List[Segment]:
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT * FROM segments WHERE track_id = ? ORDER BY segment_index",
            (track_id,)
        )
        return [self._row_to_segment(row) for row in cursor.fetchall()]

    def get_segment(self, segment_id: str) -> Optional[Segment]:
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM segments WHERE segment_id = ?", (segment_id,))
        row = cursor.fetchone()
        if row is None:
            return None
        return self._row_to_segment(row)

    def get_non_silent_segments_for_track(self, track_id: str) -> List[Segment]:
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT * FROM segments WHERE track_id = ? AND is_silent = 0 ORDER BY segment_index",
            (track_id,)
        )
        return [self._row_to_segment(row) for row in cursor.fetchall()]

    def _row_to_segment(self, row: sqlite3.Row) -> Segment:
        return Segment(
            segment_id=row["segment_id"],
            track_id=row["track_id"],
            segment_index=row["segment_index"],
            start_sec=row["start_sec"],
            end_sec=row["end_sec"],
            duration_sec=row["duration_sec"],
            is_silent=bool(row["is_silent"]),
            rms_mean=row["rms_mean"],
            fingerprint_version=row["fingerprint_version"],
            embedding_version=row["embedding_version"],
        )

    # =========================================================================
    # FINGERPRINT OPERATIONS
    # =========================================================================

    def insert_fingerprints(self, fingerprints: List[ConstellationFingerprint]) -> None:
        cursor = self.conn.cursor()
        cursor.executemany("""
            INSERT INTO fingerprints (
                fingerprint_id, segment_id, track_id, hashes, version
            ) VALUES (?, ?, ?, ?, ?)
        """, [(
            fp.fingerprint_id, fp.segment_id, fp.track_id,
            _serialize_hashes(fp.hashes), fp.version
        ) for fp in fingerprints])
        self.conn.commit()

    def get_fingerprint_for_segment(self, segment_id: str) -> Optional[ConstellationFingerprint]:
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM fingerprints WHERE segment_id = ?", (segment_id,))
        row = cursor.fetchone()
        if row is None:
            return None
        return self._row_to_fingerprint(row)

    def get_fingerprints_for_track(self, track_id: str) -> List[ConstellationFingerprint]:
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM fingerprints WHERE track_id = ?", (track_id,))
        return [self._row_to_fingerprint(row) for row in cursor.fetchall()]

    def _row_to_fingerprint(self, row: sqlite3.Row) -> ConstellationFingerprint:
        return ConstellationFingerprint(
            fingerprint_id=row["fingerprint_id"],
            segment_id=row["segment_id"],
            track_id=row["track_id"],
            hashes=_deserialize_hashes(row["hashes"]),
            version=row["version"],
        )

    # =========================================================================
    # HASH INDEX OPERATIONS
    # =========================================================================

    def index_hashes(self, fingerprints: List[ConstellationFingerprint]) -> None:
        cursor = self.conn.cursor()
        rows = []
        for fp in fingerprints:
            for time_offset_ms, hash_value in fp.hashes:
                rows.append((hash_value, fp.track_id, fp.segment_id, time_offset_ms))

        cursor.executemany("""
            INSERT INTO hash_index (hash_value, track_id, segment_id, time_offset_ms)
            VALUES (?, ?, ?, ?)
        """, rows)
        self.conn.commit()

    def lookup_hash(self, hash_value: int) -> List[Tuple[str, str, int]]:
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT track_id, segment_id, time_offset_ms FROM hash_index WHERE hash_value = ?",
            (hash_value,)
        )
        return [(row["track_id"], row["segment_id"], row["time_offset_ms"]) for row in cursor.fetchall()]

    def lookup_hashes_batch(self, hash_values: List[int]) -> Dict[int, List[Tuple[str, str, int]]]:
        if not hash_values:
            return {}

        cursor = self.conn.cursor()
        placeholders = ",".join("?" * len(hash_values))
        cursor.execute(f"""
            SELECT hash_value, track_id, segment_id, time_offset_ms
            FROM hash_index
            WHERE hash_value IN ({placeholders})
        """, hash_values)

        result: Dict[int, List[Tuple[str, str, int]]] = {h: [] for h in hash_values}
        for row in cursor.fetchall():
            result[row["hash_value"]].append((row["track_id"], row["segment_id"], row["time_offset_ms"]))

        return result

    # =========================================================================
    # EMBEDDING OPERATIONS
    # =========================================================================

    def insert_embeddings(self, embeddings: List[SegmentEmbedding]) -> None:
        cursor = self.conn.cursor()
        cursor.executemany("""
            INSERT INTO embeddings (
                embedding_id, segment_id, track_id, version,
                chroma_mean, chroma_std, tempo, onset_rate, rhythm_fingerprint,
                rms_mean, rms_std, dynamic_range, energy_envelope,
                spectral_centroid_mean, spectral_centroid_std,
                spectral_bandwidth_mean, spectral_bandwidth_std,
                spectral_flatness_mean, spectral_flatness_std,
                mfcc_mean, mfcc_std,
                key_index, key_confidence, chroma_key_relative,
                chroma_flux_mean, chroma_flux_std, tonnetz_mean,
                vocal_presence, vocal_timbre_embedding,
                band_timbre_low, band_timbre_mid, band_timbre_high,
                harmonic_ratio
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                      ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, [(
            e.embedding_id, e.segment_id, e.track_id, e.version,
            _serialize_array(e.chroma_mean), _serialize_array(e.chroma_std),
            e.tempo, e.onset_rate, _serialize_array(e.rhythm_fingerprint),
            e.rms_mean, e.rms_std, e.dynamic_range, _serialize_array(e.energy_envelope),
            e.spectral_centroid_mean, e.spectral_centroid_std,
            e.spectral_bandwidth_mean, e.spectral_bandwidth_std,
            e.spectral_flatness_mean, e.spectral_flatness_std,
            _serialize_array(e.mfcc_mean), _serialize_array(e.mfcc_std),
            e.key_index,
            e.key_confidence,
            _serialize_array(e.chroma_key_relative) if e.chroma_key_relative is not None else None,
            e.chroma_flux_mean,
            e.chroma_flux_std,
            _serialize_array(e.tonnetz_mean) if e.tonnetz_mean is not None else None,
            e.vocal_presence,
            _serialize_array(e.vocal_timbre_embedding) if e.vocal_timbre_embedding is not None else None,
            _serialize_array(e.band_timbre_low) if e.band_timbre_low is not None else None,
            _serialize_array(e.band_timbre_mid) if e.band_timbre_mid is not None else None,
            _serialize_array(e.band_timbre_high) if e.band_timbre_high is not None else None,
            e.harmonic_ratio,
        ) for e in embeddings])
        self.conn.commit()

    def get_embedding_for_segment(self, segment_id: str) -> Optional[SegmentEmbedding]:
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM embeddings WHERE segment_id = ?", (segment_id,))
        row = cursor.fetchone()
        if row is None:
            return None
        return self._row_to_embedding(row)

    def get_embeddings_for_track(self, track_id: str) -> List[SegmentEmbedding]:
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT e.* FROM embeddings e
            JOIN segments s ON e.segment_id = s.segment_id
            WHERE e.track_id = ?
            ORDER BY s.segment_index
        """, (track_id,))
        return [self._row_to_embedding(row) for row in cursor.fetchall()]

    def get_embeddings_for_segments(self, segment_ids: List[str]) -> Dict[str, SegmentEmbedding]:
        if not segment_ids:
            return {}

        cursor = self.conn.cursor()
        placeholders = ",".join("?" * len(segment_ids))
        cursor.execute(f"""
            SELECT * FROM embeddings WHERE segment_id IN ({placeholders})
        """, segment_ids)

        return {row["segment_id"]: self._row_to_embedding(row) for row in cursor.fetchall()}

    def _row_to_embedding(self, row: sqlite3.Row) -> SegmentEmbedding:
        emb = SegmentEmbedding(
            embedding_id=row["embedding_id"],
            segment_id=row["segment_id"],
            track_id=row["track_id"],
            version=row["version"],
            chroma_mean=_deserialize_array(row["chroma_mean"]),
            chroma_std=_deserialize_array(row["chroma_std"]),
            tempo=row["tempo"],
            onset_rate=row["onset_rate"],
            rhythm_fingerprint=_deserialize_array(row["rhythm_fingerprint"]),
            rms_mean=row["rms_mean"],
            rms_std=row["rms_std"],
            dynamic_range=row["dynamic_range"],
            energy_envelope=_deserialize_array(row["energy_envelope"]),
            spectral_centroid_mean=row["spectral_centroid_mean"],
            spectral_centroid_std=row["spectral_centroid_std"],
            spectral_bandwidth_mean=row["spectral_bandwidth_mean"],
            spectral_bandwidth_std=row["spectral_bandwidth_std"],
            spectral_flatness_mean=row["spectral_flatness_mean"],
            spectral_flatness_std=row["spectral_flatness_std"],
            mfcc_mean=_deserialize_array(row["mfcc_mean"]),
            mfcc_std=_deserialize_array(row["mfcc_std"]),
        )
        # v2 fields (may be NULL for v1 data)
        keys = row.keys()
        if "key_index" in keys and row["key_index"] is not None:
            emb.key_index = row["key_index"]
            emb.key_confidence = row["key_confidence"]
            emb.chroma_key_relative = _deserialize_array(row["chroma_key_relative"]) if row["chroma_key_relative"] else None
            emb.chroma_flux_mean = row["chroma_flux_mean"]
            emb.chroma_flux_std = row["chroma_flux_std"]
            emb.tonnetz_mean = _deserialize_array(row["tonnetz_mean"]) if row["tonnetz_mean"] else None
            emb.vocal_presence = row["vocal_presence"]
            emb.vocal_timbre_embedding = _deserialize_array(row["vocal_timbre_embedding"]) if row["vocal_timbre_embedding"] else None
            emb.band_timbre_low = _deserialize_array(row["band_timbre_low"]) if row["band_timbre_low"] else None
            emb.band_timbre_mid = _deserialize_array(row["band_timbre_mid"]) if row["band_timbre_mid"] else None
            emb.band_timbre_high = _deserialize_array(row["band_timbre_high"]) if row["band_timbre_high"] else None
            emb.harmonic_ratio = row["harmonic_ratio"]
        return emb

    # =========================================================================
    # DYNAMIC EMBEDDING OPERATIONS
    # =========================================================================

    def insert_dynamic_embeddings(self, embeddings: List[DynamicEmbedding]) -> None:
        cursor = self.conn.cursor()
        cursor.executemany("""
            INSERT INTO dynamic_embeddings (
                dynamic_id, segment_id, track_id, version, window_size_sec,
                energy_trajectory, brightness_trajectory, onset_density_trajectory,
                chroma_flux_trajectory, band_onset_low, band_onset_low_mid,
                band_onset_high_mid, band_onset_high, syncopation_ratio,
                syncopation_phase, swing_median, swing_iqr,
                energy_brightness_coupling, onset_energy_coupling,
                estimated_tempo, tempo_confidence
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, [(
            e.dynamic_id, e.segment_id, e.track_id, e.version, e.window_size_sec,
            _serialize_array(e.energy_trajectory),
            _serialize_array(e.brightness_trajectory),
            _serialize_array(e.onset_density_trajectory),
            _serialize_array(e.chroma_flux_trajectory),
            _serialize_array(e.band_onset_low),
            _serialize_array(e.band_onset_low_mid),
            _serialize_array(e.band_onset_high_mid),
            _serialize_array(e.band_onset_high),
            e.syncopation_ratio, e.syncopation_phase,
            e.swing_median, e.swing_iqr,
            e.energy_brightness_coupling, e.onset_energy_coupling,
            e.estimated_tempo, e.tempo_confidence
        ) for e in embeddings])
        self.conn.commit()

    def get_dynamic_embedding_for_segment(self, segment_id: str) -> Optional[DynamicEmbedding]:
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT * FROM dynamic_embeddings WHERE segment_id = ? AND window_size_sec = 2.0",
            (segment_id,)
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return self._row_to_dynamic_embedding(row)

    def get_dynamic_embeddings_for_track(self, track_id: str) -> List[DynamicEmbedding]:
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT d.* FROM dynamic_embeddings d
            JOIN segments s ON d.segment_id = s.segment_id
            WHERE d.track_id = ? AND d.window_size_sec = 2.0
            ORDER BY s.segment_index
        """, (track_id,))
        return [self._row_to_dynamic_embedding(row) for row in cursor.fetchall()]

    def get_dynamic_embeddings_for_segments(self, segment_ids: List[str]) -> Dict[str, DynamicEmbedding]:
        if not segment_ids:
            return {}

        cursor = self.conn.cursor()
        placeholders = ",".join("?" * len(segment_ids))
        cursor.execute(f"""
            SELECT * FROM dynamic_embeddings
            WHERE segment_id IN ({placeholders}) AND window_size_sec = 2.0
        """, segment_ids)

        return {row["segment_id"]: self._row_to_dynamic_embedding(row) for row in cursor.fetchall()}

    def _row_to_dynamic_embedding(self, row: sqlite3.Row) -> DynamicEmbedding:
        return DynamicEmbedding(
            dynamic_id=row["dynamic_id"],
            segment_id=row["segment_id"],
            track_id=row["track_id"],
            version=row["version"],
            window_size_sec=row["window_size_sec"],
            energy_trajectory=_deserialize_array(row["energy_trajectory"]),
            brightness_trajectory=_deserialize_array(row["brightness_trajectory"]),
            onset_density_trajectory=_deserialize_array(row["onset_density_trajectory"]),
            chroma_flux_trajectory=_deserialize_array(row["chroma_flux_trajectory"]),
            band_onset_low=_deserialize_array(row["band_onset_low"]),
            band_onset_low_mid=_deserialize_array(row["band_onset_low_mid"]),
            band_onset_high_mid=_deserialize_array(row["band_onset_high_mid"]),
            band_onset_high=_deserialize_array(row["band_onset_high"]),
            syncopation_ratio=row["syncopation_ratio"],
            syncopation_phase=row["syncopation_phase"],
            swing_median=row["swing_median"],
            swing_iqr=row["swing_iqr"],
            energy_brightness_coupling=row["energy_brightness_coupling"],
            onset_energy_coupling=row["onset_energy_coupling"],
            estimated_tempo=row["estimated_tempo"],
            tempo_confidence=row["tempo_confidence"],
        )

    # =========================================================================
    # HARMONY EMBEDDING OPERATIONS
    # =========================================================================

    def insert_harmony_embeddings(self, embeddings: List[HarmonyEmbedding]) -> None:
        cursor = self.conn.cursor()
        cursor.executemany("""
            INSERT INTO harmony_embeddings (
                harmony_id, segment_id, track_id, version, window_size_sec,
                key_index, key_confidence, chroma_key_relative, tonnetz_mean,
                chroma_flux_mean, chroma_flux_std
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, [(
            e.harmony_id, e.segment_id, e.track_id, e.version, e.window_size_sec,
            e.key_index, e.key_confidence,
            _serialize_array(e.chroma_key_relative),
            _serialize_array(e.tonnetz_mean),
            e.chroma_flux_mean, e.chroma_flux_std,
        ) for e in embeddings])
        self.conn.commit()

    def get_harmony_embeddings_for_track(
        self, track_id: str, window_size_sec: Optional[float] = None
    ) -> List[HarmonyEmbedding]:
        cursor = self.conn.cursor()
        if window_size_sec is not None:
            cursor.execute("""
                SELECT h.* FROM harmony_embeddings h
                JOIN segments s ON h.segment_id = s.segment_id
                WHERE h.track_id = ? AND h.window_size_sec = ?
                ORDER BY s.segment_index
            """, (track_id, window_size_sec))
        else:
            cursor.execute("""
                SELECT h.* FROM harmony_embeddings h
                JOIN segments s ON h.segment_id = s.segment_id
                WHERE h.track_id = ?
                ORDER BY h.window_size_sec, s.segment_index
            """, (track_id,))
        return [self._row_to_harmony_embedding(row) for row in cursor.fetchall()]

    def get_harmony_embeddings_for_segment(self, segment_id: str) -> List[HarmonyEmbedding]:
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT * FROM harmony_embeddings WHERE segment_id = ? ORDER BY window_size_sec",
            (segment_id,)
        )
        return [self._row_to_harmony_embedding(row) for row in cursor.fetchall()]

    def _row_to_harmony_embedding(self, row: sqlite3.Row) -> HarmonyEmbedding:
        return HarmonyEmbedding(
            harmony_id=row["harmony_id"],
            segment_id=row["segment_id"],
            track_id=row["track_id"],
            version=row["version"],
            window_size_sec=row["window_size_sec"],
            key_index=row["key_index"],
            key_confidence=row["key_confidence"],
            chroma_key_relative=_deserialize_array(row["chroma_key_relative"]),
            tonnetz_mean=_deserialize_array(row["tonnetz_mean"]),
            chroma_flux_mean=row["chroma_flux_mean"],
            chroma_flux_std=row["chroma_flux_std"],
        )

    # =========================================================================
    # VIBE DESCRIPTOR OPERATIONS
    # =========================================================================

    def insert_vibe_descriptor(self, descriptor: TrackVibeDescriptor) -> None:
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT INTO vibe_descriptors (
                descriptor_id, track_id, version, descriptor,
                energy_arc_summary, brightness_arc_summary, onset_arc_summary,
                pitch_motion_summary, groove_summary, coupling_summary, tempo_summary
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            descriptor.descriptor_id, descriptor.track_id, descriptor.version,
            _serialize_array(descriptor.descriptor),
            _serialize_array(descriptor.energy_arc_summary),
            _serialize_array(descriptor.brightness_arc_summary),
            _serialize_array(descriptor.onset_arc_summary),
            _serialize_array(descriptor.pitch_motion_summary),
            _serialize_array(descriptor.groove_summary),
            _serialize_array(descriptor.coupling_summary),
            _serialize_array(descriptor.tempo_summary),
        ))
        self.conn.commit()

    def get_vibe_descriptor(self, track_id: str) -> Optional[TrackVibeDescriptor]:
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM vibe_descriptors WHERE track_id = ?", (track_id,))
        row = cursor.fetchone()
        if row is None:
            return None
        return self._row_to_vibe_descriptor(row)

    def get_all_vibe_descriptors(self) -> List[TrackVibeDescriptor]:
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM vibe_descriptors")
        return [self._row_to_vibe_descriptor(row) for row in cursor.fetchall()]

    def _row_to_vibe_descriptor(self, row: sqlite3.Row) -> TrackVibeDescriptor:
        return TrackVibeDescriptor(
            descriptor_id=row["descriptor_id"],
            track_id=row["track_id"],
            version=row["version"],
            descriptor=_deserialize_array(row["descriptor"]),
            energy_arc_summary=_deserialize_array(row["energy_arc_summary"]),
            brightness_arc_summary=_deserialize_array(row["brightness_arc_summary"]),
            onset_arc_summary=_deserialize_array(row["onset_arc_summary"]),
            pitch_motion_summary=_deserialize_array(row["pitch_motion_summary"]),
            groove_summary=_deserialize_array(row["groove_summary"]),
            coupling_summary=_deserialize_array(row["coupling_summary"]),
            tempo_summary=_deserialize_array(row["tempo_summary"]),
        )

    # =========================================================================
    # UTILITY OPERATIONS
    # =========================================================================

    def get_library_stats(self) -> Dict[str, Any]:
        cursor = self.conn.cursor()

        cursor.execute("SELECT COUNT(*) as count FROM tracks")
        n_tracks = cursor.fetchone()["count"]

        cursor.execute("SELECT COUNT(*) as count FROM segments")
        n_segments = cursor.fetchone()["count"]

        cursor.execute("SELECT COUNT(*) as count FROM segments WHERE is_silent = 0")
        n_non_silent = cursor.fetchone()["count"]

        cursor.execute("SELECT COUNT(*) as count FROM hash_index")
        n_hashes = cursor.fetchone()["count"]

        cursor.execute("SELECT COUNT(*) as count FROM dynamic_embeddings")
        n_dynamic = cursor.fetchone()["count"]

        cursor.execute("SELECT COUNT(*) as count FROM vibe_descriptors")
        n_vibe = cursor.fetchone()["count"]

        cursor.execute("SELECT SUM(duration_sec) as total FROM tracks")
        total_duration = cursor.fetchone()["total"] or 0.0

        return {
            "n_tracks": n_tracks,
            "n_segments": n_segments,
            "n_non_silent_segments": n_non_silent,
            "n_indexed_hashes": n_hashes,
            "n_dynamic_embeddings": n_dynamic,
            "n_vibe_descriptors": n_vibe,
            "total_duration_sec": total_duration,
            "total_duration_hours": total_duration / 3600.0,
        }

    def close(self) -> None:
        self.conn.close()
