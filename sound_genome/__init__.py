"""
Sound Genome: Content-based Music Similarity Engine
====================================================

A scalable foundation for audio similarity search based on objective
measurable properties: pitch, time/rhythm, loudness/energy, and timbre.

Architecture:
- Level 1: Fast candidate retrieval via constellation fingerprints
- Level 2: Rich similarity scoring via MNN + offset-lane clustering

Core invariants (must never change without versioning):
- Feature extraction algorithms
- Fingerprint generation
- MNN selection with distribution-based cutoff
- Offset-lane clustering and merging
- Similarity scoring formulas
"""

__version__ = "0.1.0"
__fingerprint_version__ = "fp_v1"
__embedding_version__ = "emb_v1"
