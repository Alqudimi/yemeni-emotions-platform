"""Development settings: permissive hosts, verbose errors, local sqlite."""

from __future__ import annotations

import os

from .base import *  # noqa: F401,F403
from .base import ALLOWED_HOSTS  # noqa: F401  (re-export)

DEBUG = True
ALLOWED_HOSTS = ["*"] if os.getenv("DJANGO_ALLOWED_HOSTS", "*") == "*" else ALLOWED_HOSTS
