"""Local model paths. Set MID_LLM_PATH to a local Qwen2.5-7B-Instruct directory."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PATH_TO_LLM = {
    "Qwen25": os.environ.get("MID_LLM_PATH", str(ROOT / "models/Qwen2.5-7B-Instruct"))
}
DEFAULT_IMAGE_PATCH_TOKEN = "<ImageHere>"
DEFAULT_AUDIO_PATCH_TOKEN = "<AudioHere>"
DEFAULT_FRAME_PATCH_TOKEN = "<FrameHere>"
DEFAULT_FACE_PATCH_TOKEN = "<FaceHere>"
DEFAULT_TEXT_PATCH_TOKEN = "<TextHere>"
DEFAULT_MULTI_PATCH_TOKEN = "<MultiHere>"
DEFAULT_SYMBOL_PATCH_TOKEN = "<SymbolHere>"
DEFAULT_RELATION_PATCH_TOKEN = "<RelationHere>"
IGNORE_INDEX = -100
