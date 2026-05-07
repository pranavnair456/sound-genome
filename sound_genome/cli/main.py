#!/usr/bin/env python3
"""
Sound Genome CLI

Commands:
  ingest    - Ingest audio files into the library
  query     - Find similar tracks (supports static, dynamic, and combined ranking)
  stats     - Show library statistics
  list      - List tracks in the library
"""

import sys
import json
import logging
import argparse
from pathlib import Path
from typing import List, Optional
from datetime import datetime

from ..storage.sqlite_backend import SQLiteStorage
from ..retrieval.brute_force import BruteForceRetriever
from ..engine import SoundGenomeEngine
from ..core.constants import DEFAULT_STATIC_WEIGHT_ALPHA


def setup_logging(verbose: bool = False):
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def get_engine(
    db_path: str,
    alpha: float = DEFAULT_STATIC_WEIGHT_ALPHA,
    enable_vibe_retrieval: bool = True,
) -> SoundGenomeEngine:
    """Create engine with SQLite storage and brute-force retriever."""
    storage = SQLiteStorage(db_path)
    retriever = BruteForceRetriever(storage)
    return SoundGenomeEngine(
        storage, retriever,
        alpha=alpha,
        enable_vibe_retrieval=enable_vibe_retrieval,
    )


def find_audio_files(path: str, recursive: bool = True) -> List[str]:
    """Find audio files in a directory."""
    extensions = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac"}
    p = Path(path)

    if p.is_file():
        return [str(p)] if p.suffix.lower() in extensions else []

    if recursive:
        files = list(p.rglob("*"))
    else:
        files = list(p.glob("*"))

    return sorted([str(f) for f in files if f.suffix.lower() in extensions])


def cmd_ingest(args):
    """Ingest audio files."""
    engine = get_engine(args.db)

    # Find files
    files = []
    for path in args.paths:
        files.extend(find_audio_files(path, recursive=args.recursive))

    if not files:
        print("No audio files found.")
        return

    extract_dynamic = not args.no_dynamic
    print(f"Found {len(files)} audio file(s) to ingest")
    if not extract_dynamic:
        print("(Dynamic embedding extraction disabled)")

    # Ingest each file
    success_count = 0
    skip_count = 0
    error_count = 0

    for i, file_path in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {Path(file_path).name}...", end=" ", flush=True)
        try:
            track = engine.ingest(
                file_path,
                skip_if_exists=not args.force,
                extract_dynamic=extract_dynamic,
            )
            if track:
                print(f"OK (id={track.track_id[:8]})")
                success_count += 1
            else:
                print("SKIPPED (duplicate)")
                skip_count += 1
        except Exception as e:
            print(f"ERROR: {e}")
            error_count += 1
            if args.verbose:
                import traceback
                traceback.print_exc()

    print(f"\nIngested: {success_count}, Skipped: {skip_count}, Errors: {error_count}")

    # Show stats
    stats = engine.get_library_stats()
    print(f"\nLibrary: {stats['n_tracks']} tracks, {stats['n_segments']} segments, "
          f"{stats['total_duration_hours']:.1f} hours")


def cmd_query(args):
    """Query for similar tracks."""
    # Parse alpha if provided
    alpha = args.static_weight if hasattr(args, 'static_weight') and args.static_weight is not None else None

    engine = get_engine(
        args.db,
        alpha=alpha if alpha else DEFAULT_STATIC_WEIGHT_ALPHA,
        enable_vibe_retrieval=not args.no_vibe,
    )

    print(f"Query: {args.file}")
    print(f"Ranking: {args.rank}" + (f" (alpha={alpha})" if alpha else ""))
    print("-" * 60)

    result = engine.query(
        query_path=args.file,
        max_results=args.top,
        exclude_self=not args.include_self,
        ranking_mode=args.rank,
        alpha=alpha,
        use_vibe_retrieval=not args.no_vibe,
    )

    print(f"Duration: {result.query_duration_sec:.1f}s, Segments: {result.query_n_segments}")
    print(f"Level 1 Constellation: {result.constellation_candidates_found} candidates, "
          f"{result.constellation_hash_matches_total} hash matches")
    if result.vibe_candidates_found > 0:
        print(f"Level 1 Vibe: {result.vibe_candidates_found} candidates")
    print(f"Total unique candidates: {result.total_unique_candidates}")
    print(f"Level 2: Scored in {result.level2_time_sec:.3f}s")
    print(f"Total time: {result.total_time_sec:.3f}s")
    print("-" * 60)

    if not result.similar_tracks:
        print("No similar tracks found.")
        return

    print(f"\nTop {len(result.similar_tracks)} similar tracks (ranked by {args.rank}):\n")

    for i, track in enumerate(result.similar_tracks, 1):
        print(f"{i}. {Path(track.candidate_file_path).name}")

        # Three-view similarity display
        static_sim = track.overall_static_similarity or track.overall_similarity
        dynamic_sim = track.overall_dynamic_similarity
        combined_sim = track.overall_combined_similarity or static_sim

        sim_str = f"   Similarity: Static={static_sim:.4f}"
        if dynamic_sim is not None:
            sim_str += f", Dynamic={dynamic_sim:.4f}"
        sim_str += f", Combined={combined_sim:.4f}"
        print(sim_str)

        # Static breakdown
        print(f"   Static breakdown: P:{track.pitch_similarity:.2f} T:{track.time_similarity:.2f} "
              f"L:{track.loudness_similarity:.2f} Ti:{track.timbre_similarity:.2f}")

        # Retrieval lanes
        if track.retrieval_lanes:
            print(f"   Found via: {', '.join(track.retrieval_lanes)}")

        print(f"   Coverage: query={track.query_coverage:.1%}, candidate={track.candidate_coverage:.1%}")
        print(f"   Matched: {track.total_matched_duration_sec:.1f}s in {track.n_matches} segments")

        # Match breakdown
        n_structural = len(track.structural_matches) if track.structural_matches else 0
        n_vibe = len(track.vibe_matches) if track.vibe_matches else 0
        if n_structural > 0 or n_vibe > 0:
            print(f"   Match types: {n_structural} structural, {n_vibe} vibe")

        print(f"   Dominant offset: {track.dominant_lane_offset_sec:.1f}s")

        if args.verbose and track.merged_matches:
            print(f"   Matches:")
            for m in track.merged_matches[:5]:
                sim_val = m.combined_similarity or m.static_similarity or m.similarity.get('overall', 0.0)
                print(f"     [{m.query_start_sec:.1f}-{m.query_end_sec:.1f}s] <-> "
                      f"[{m.candidate_start_sec:.1f}-{m.candidate_end_sec:.1f}s] "
                      f"sim={sim_val:.3f} ({m.match_type})")
            if len(track.merged_matches) > 5:
                print(f"     ... and {len(track.merged_matches) - 5} more")

        print()

    # Export to JSON if requested
    if args.output:
        export_data = {
            "query": {
                "path": result.query_track_path,
                "duration_sec": result.query_duration_sec,
                "n_segments": result.query_n_segments,
            },
            "ranking": {
                "mode": result.ranking_mode,
                "static_weight_alpha": result.static_weight_alpha,
            },
            "timing": {
                "level1_constellation_sec": result.level1_constellation_time_sec,
                "level1_vibe_sec": result.level1_vibe_time_sec,
                "level2_sec": result.level2_time_sec,
                "total_sec": result.total_time_sec,
            },
            "level1_stats": {
                "constellation_candidates": result.constellation_candidates_found,
                "constellation_hash_matches": result.constellation_hash_matches_total,
                "vibe_candidates": result.vibe_candidates_found,
                "total_unique_candidates": result.total_unique_candidates,
            },
            "results": [
                {
                    "track_id": t.candidate_track_id,
                    "file_path": t.candidate_file_path,
                    "three_view_similarity": {
                        "static": t.overall_static_similarity,
                        "dynamic": t.overall_dynamic_similarity,
                        "combined": t.overall_combined_similarity,
                    },
                    "static_breakdown": {
                        "overall": t.overall_similarity,
                        "pitch": t.pitch_similarity,
                        "time": t.time_similarity,
                        "loudness": t.loudness_similarity,
                        "timbre": t.timbre_similarity,
                    },
                    "retrieval_lanes": t.retrieval_lanes,
                    "coverage": {
                        "query": t.query_coverage,
                        "candidate": t.candidate_coverage,
                    },
                    "matched_duration_sec": t.total_matched_duration_sec,
                    "n_matches": t.n_matches,
                    "n_structural_matches": len(t.structural_matches) if t.structural_matches else 0,
                    "n_vibe_matches": len(t.vibe_matches) if t.vibe_matches else 0,
                    "dominant_offset_sec": t.dominant_lane_offset_sec,
                    "matches": [
                        {
                            "query_start": m.query_start_sec,
                            "query_end": m.query_end_sec,
                            "candidate_start": m.candidate_start_sec,
                            "candidate_end": m.candidate_end_sec,
                            "duration": m.duration_sec,
                            "offset": m.offset_sec,
                            "lane_id": m.lane_id,
                            "match_type": m.match_type,
                            "static_similarity": m.static_similarity,
                            "dynamic_similarity": m.dynamic_similarity,
                            "combined_similarity": m.combined_similarity,
                            "similarity": m.similarity,
                        }
                        for m in t.merged_matches
                    ],
                    "debug": t.debug,
                }
                for t in result.similar_tracks
            ],
            "debug": result.debug,
        }

        with open(args.output, "w") as f:
            json.dump(export_data, f, indent=2)
        print(f"Results exported to: {args.output}")


def cmd_stats(args):
    """Show library statistics."""
    engine = get_engine(args.db)
    stats = engine.get_library_stats()

    print("Library Statistics")
    print("-" * 40)
    print(f"Tracks:              {stats['n_tracks']}")
    print(f"Segments:            {stats['n_segments']}")
    print(f"Non-silent segments: {stats['n_non_silent_segments']}")
    print(f"Indexed hashes:      {stats['n_indexed_hashes']:,}")
    print(f"Total duration:      {stats['total_duration_hours']:.2f} hours")

    if stats['n_tracks'] > 0:
        avg_segments = stats['n_segments'] / stats['n_tracks']
        avg_duration = stats['total_duration_sec'] / stats['n_tracks']
        print(f"Avg segments/track:  {avg_segments:.1f}")
        print(f"Avg track duration:  {avg_duration:.1f}s")


def cmd_list(args):
    """List tracks in the library."""
    storage = SQLiteStorage(args.db)
    tracks = storage.get_all_tracks()

    if not tracks:
        print("Library is empty.")
        return

    print(f"Library contains {len(tracks)} track(s):\n")

    for i, track in enumerate(tracks, 1):
        print(f"{i}. {Path(track.file_path).name}")
        print(f"   ID: {track.track_id}")
        print(f"   Duration: {track.duration_sec:.1f}s, Segments: {track.n_segments}")
        print(f"   Ingested: {track.ingested_at}")
        print()


def main():
    parser = argparse.ArgumentParser(
        description="Sound Genome: Content-based music similarity engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--db",
        default="sound_genome.db",
        help="Path to SQLite database (default: sound_genome.db)",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose output",
    )

    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest audio files")
    ingest_parser.add_argument("paths", nargs="+", help="Files or directories to ingest")
    ingest_parser.add_argument("-r", "--recursive", action="store_true", default=True,
                               help="Recursively search directories (default: True)")
    ingest_parser.add_argument("-f", "--force", action="store_true",
                               help="Force re-ingest even if file exists")
    ingest_parser.add_argument("--no-dynamic", action="store_true",
                               help="Skip dynamic embedding extraction (faster, less accurate)")

    # Query command
    query_parser = subparsers.add_parser("query", help="Find similar tracks")
    query_parser.add_argument("file", help="Query audio file")
    query_parser.add_argument("-n", "--top", type=int, default=10,
                              help="Number of results (default: 10)")
    query_parser.add_argument("-o", "--output", help="Export results to JSON file")
    query_parser.add_argument("--include-self", action="store_true",
                              help="Include query file in results if in library")
    query_parser.add_argument("--rank", choices=["static", "dynamic", "combined"],
                              default="combined",
                              help="Ranking mode: static, dynamic, or combined (default: combined)")
    query_parser.add_argument("--static-weight", "--alpha", type=float,
                              help=f"Weight for static similarity in combined ranking [0.0-1.0] "
                                   f"(default: {DEFAULT_STATIC_WEIGHT_ALPHA})")
    query_parser.add_argument("--no-vibe", action="store_true",
                              help="Disable vibe-lane retrieval (use constellation only)")

    # Stats command
    stats_parser = subparsers.add_parser("stats", help="Show library statistics")

    # List command
    list_parser = subparsers.add_parser("list", help="List tracks in library")

    args = parser.parse_args()
    setup_logging(args.verbose)

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    if args.command == "ingest":
        cmd_ingest(args)
    elif args.command == "query":
        cmd_query(args)
    elif args.command == "stats":
        cmd_stats(args)
    elif args.command == "list":
        cmd_list(args)


if __name__ == "__main__":
    main()
