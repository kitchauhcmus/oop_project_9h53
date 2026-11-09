"""Backward-compatible imports for the old data.cache location."""

from ..utils.download import cache, cached_file, get_cache_dir

__all__ = ["cache", "cached_file", "get_cache_dir"]
