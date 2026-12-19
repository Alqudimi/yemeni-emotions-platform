"""Yemeni Emotions Platform — settings package.

Split settings following the 12-factor methodology:
- base: shared defaults (apps, middleware, DRF, engine wiring)
- dev: local development overrides
- prod: production hardening
"""

from __future__ import annotations

from .base import *  # noqa: F401,F403
from .base import ALLOWED_HOSTS as ALLOWED_HOSTS  # noqa: F401  (explicit re-export)
from .base import DEBUG as DEBUG  # noqa: F401
from .base import SECRET_KEY as SECRET_KEY  # noqa: F401
