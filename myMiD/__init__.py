"""MiD-ERC main-experiment package."""

import sys
from pathlib import Path
from myMiD.common.registry import registry

ROOT = Path(__file__).resolve().parent
registry.register_path("library_root", str(ROOT))
registry.register_path("repo_root", str(ROOT.parent))
registry.register_path("cache_root", str(ROOT.parent / "cache"))
registry.register("MAX_INT", sys.maxsize)
registry.register("SPLIT_NAMES", ["train", "val", "test"])
