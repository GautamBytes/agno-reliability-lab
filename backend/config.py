"""Central configuration, pinned versions, and project-local paths."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / ".cache"
HF_CACHE_DIR = CACHE_DIR / "hf"
DATA_DIR = PROJECT_ROOT / "data"
FIXTURES_DIR = DATA_DIR / "fixtures"
SLACK_DATA_DIR = DATA_DIR / "slack"
MEMORY_DATA_DIR = DATA_DIR / "memory"
RUNTIME_DIR = Path(os.environ.get("AGNO_LAB_RUNTIME", DATA_DIR / "runtime"))
FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"

# Keep HuggingFace and model caches strictly inside the project folder
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(HF_CACHE_DIR / "hub"))

# Pinned local MLX model (verified on Apple M4 24GB unified memory)
PINNED_MLX_REPO = "mlx-community/Qwen2.5-3B-Instruct-4bit"
# Populated/verified against HuggingFace revision SHA during environment check
PINNED_MLX_REVISION_FILE = DATA_DIR / "pinned_model_manifest.json"

PINNED_AGNO_VERSION = "3.3.5"

# Shared safety limits
MAX_FIXTURE_BYTES = 512 * 1024  # 512 KB cap per recorded run fixture
MAX_FIELD_CHARS = 16_384

for _d in (CACHE_DIR, HF_CACHE_DIR, FIXTURES_DIR, SLACK_DATA_DIR, MEMORY_DATA_DIR, RUNTIME_DIR):
    _d.mkdir(parents=True, exist_ok=True)
