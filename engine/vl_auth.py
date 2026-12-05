"""
VolumeLens JWT auto-refresh.
Logs in via /auth/login, writes fresh token to VL_TOKEN env var.
Called on startup and by a background task every 6 days.

Credentials come from VL_EMAIL + VL_PASSWORD env vars.
"""
import logging
import os
import time
from typing import Optional

import requests

log = logging.getLogger(__name__)

VL_BASE = "https://volumelens.com/api"


def login(email: str = "", password: str = "") -> Optional[str]:
    """Login to VolumeLens and return JWT token."""
    email = email or os.environ.get("VL_EMAIL", "")
    password = password or os.environ.get("VL_PASSWORD", "")
    if not email or not password:
        log.debug("VL credentials not set (VL_EMAIL, VL_PASSWORD)")
        return None

    try:
        r = requests.post(
            f"{VL_BASE}/auth/login",
            json={"email": email, "password": password},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=15,
        )
        if r.status_code != 200:
            log.warning("VL login failed: HTTP %d", r.status_code)
            return None
        data = r.json()
        token = data.get("token")
        if token:
            log.info("VL login successful, got fresh token")
            return token
        log.warning("VL login response missing token")
        return None
    except Exception as e:
        log.warning("VL login error: %s", e)
        return None


def refresh_token() -> Optional[str]:
    """Get a fresh token and update vl_fetcher."""
    from . import vl_fetcher

    token = login()
    if token:
        vl_fetcher.set_token(token)
        vl_fetcher._token_expired = False
        os.environ["VL_TOKEN"] = token
        return token
    return None


def ensure_token() -> bool:
    """Ensure we have a valid VL token. Tries env var first, then login."""
    from . import vl_fetcher

    existing = os.environ.get("VL_TOKEN", "")
    if existing and not vl_fetcher._token_expired:
        vl_fetcher.set_token(existing)
        return True

    token = refresh_token()
    return token is not None
