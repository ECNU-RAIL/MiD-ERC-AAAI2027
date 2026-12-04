"""Compatibility helpers for checkpoints created before the MiD rename."""

_LEGACY_MID_PREFIX = "causalerc_"
_MID_PREFIX = "mid_"


def remap_legacy_mid_key(key):
    """Map legacy MiD module prefixes to their current names."""
    return key.replace(_LEGACY_MID_PREFIX, _MID_PREFIX)
