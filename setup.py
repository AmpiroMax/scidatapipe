"""Install the scidatapipe package."""
from pathlib import Path

from setuptools import find_packages, setup

HERE = Path(__file__).parent
README = (HERE / "README.md").read_text(encoding="utf-8") if (HERE / "README.md").exists() else ""

setup(
    name="scidatapipe",
    version="0.1.0",
    description=(
        "Normalization + SFT/GRPO dataset builder for scientific historical expert "
        "submissions (Task 1 trajectories, Task 2 assertion reviews)."
    ),
    long_description=README,
    long_description_content_type="text/markdown",
    python_requires=">=3.10",
    packages=find_packages(exclude=("tests", "tests.*")),
    install_requires=[
        "pyyaml>=6.0",
        "pymupdf>=1.24.0",
        "requests>=2.31.0",
        "jsonschema>=4.20.0",
        "pydantic>=2.5.0",
        "tqdm>=4.66.0",
    ],
    entry_points={
        "console_scripts": [
            "scidatapipe = scidatapipe.pipeline:main",
            "scidatapipe-normalize-task1 = scidatapipe.normalize_task1.normalizer:main",
            "scidatapipe-normalize-task2 = scidatapipe.normalize_task2.normalizer:main",
            "scidatapipe-extract-images = scidatapipe.download_images.extractor:main",
            "scidatapipe-build-sft = scidatapipe.build_sft.builder:main",
            "scidatapipe-build-grpo = scidatapipe.build_grpo.builder:main",
        ],
    },
)
