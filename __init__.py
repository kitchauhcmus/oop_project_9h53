"""Legacy root-level exports; prefer the ``nineh53.utils`` package."""

try:
    from .utils.download import cache, cached_file, get_cache_dir
except ImportError:
    from utils.download import cache, cached_file, get_cache_dir

__all__ = ["cache", "cached_file", "get_cache_dir"]
