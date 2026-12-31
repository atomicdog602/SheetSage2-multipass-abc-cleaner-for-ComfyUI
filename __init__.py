"""SheetSage2 ABC cleaner — ComfyUI custom-node package (v0.13.10).

Drop this folder into ComfyUI/custom_nodes/. ComfyUI imports this module
and reads NODE_CLASS_MAPPINGS / NODE_DISPLAY_NAME_MAPPINGS, and loads the
frontend extension in ./web (WEB_DIRECTORY) that shows a toast when split
mode's best_guess joins a mismatched overlap and (v11) clears the report /
ABC display boxes when Run is clicked.
"""

from .abc_cleaner import DEFAULT_MAX_DURATION_S, __version__, clean_abc
from .abc_cleaner import (  # split mode (multipass.py may import these by name)
    DEFAULT_OVERLAP_MISMATCH,
    DEFAULT_SPLIT_MIN_SCORE,
    DEFAULT_SPLIT_OVERLAP_S,
    DEFAULT_TRIM_NOISY_TAIL,
    DEFAULT_VOTE_OVERLAP,
    MAX_SPLIT_OVERLAP_S,
    MIN_SPLIT_OVERLAP_S,
    MIN_SPLIT_TOTAL_S,
    OVERLAP_MISMATCH_CHOICES,
    OverlapMismatchError,
    format_mmss,
    normalize_overlap_mismatch,
    plan_split,
    plan_split_bpm,
    split_geometry,
    stitch_abc,
)
from .comfy_node import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

# ComfyUI serves every .js file under ./web to the browser (web/js/abc_cleaner_toast.js and,
# v12.2, web/js/abc_cleaner_reset.js).
WEB_DIRECTORY = "./web"

__all__ = [
    "__version__",
    "DEFAULT_MAX_DURATION_S",
    "clean_abc",
    "stitch_abc",
    "plan_split",
    "plan_split_bpm",
    "split_geometry",
    "OverlapMismatchError",
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "WEB_DIRECTORY",
]
