"""Single source of truth for the RETRACK Studio version."""

from __future__ import annotations

__version__ = "1.0.0"
__version_info__ = (1, 0, 0)

APP_NAME = "RETRACK Studio"
APP_SLUG = "retrack"
APP_TAGLINE = "Reverse engineer the track. Learn how it was built. Play it live."

#: Bumped whenever the on-disk analysis cache layout changes in an
#: incompatible way. Caches with a different value are silently discarded.
CACHE_SCHEMA_VERSION = 4

#: Bumped whenever the reconstructed project model changes incompatibly.
PROJECT_SCHEMA_VERSION = 2
