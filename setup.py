"""Setup script for Sound Genome."""

from setuptools import setup, find_packages

setup(
    name="sound_genome",
    version="0.1.0",
    description="Content-based music similarity engine",
    author="Sound Genome Project",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.22.0",
        "scipy>=1.9.0",
        "librosa>=0.10.0",
        "soundfile>=0.12.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "sound-genome=sound_genome.cli.main:main",
        ],
    },
)
