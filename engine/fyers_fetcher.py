"""
Fyers API v3 historical data fetcher for VOrderBlock.
Provides up to 1 year of 5m intraday OHLCV data for NSE stocks.

Setup:
  1. Create free Fyers account at https://fyers.in
  2. Create API app at https://myapi.fyers.in/dashboard
  3. Set env vars: FYERS_APP_ID, FYERS_SECRET
  4. Set redirect URL in Fyers app to: http://127.0.0.1:8000/api/fyers/callback
  5. Visit /api/fyers/login to authorize (once per day, token expires 6:30 AM IST)

Usage:
  python -m engine.fyers_fetcher --backfill          # backfill 1 year for all stocks
  python -m engine.fyers_fetcher --backfill RELIANCE  # backfill one stock
  python -m engine.fyers_fetcher --status             # check Fyers connectivity
"""

import json
import os
import sys
import time
import logging
from datetime import datetime, timedelta, timezone, date
from pathlib import Path

import pandas as pd

from .config import ALL_SYMBOLS

IST = timezone(timedelta(hours=5, minutes=30))
DATA_DIR = Path(__file__).parent.parent / "data"
TOKEN_FILE = DATA_DIR / "fyers_token.json"
REDIRECT_URI = "http://127.0.0.1:8000/api/fyers/callback"

log = logging.getLogger(__name__)

CHUNK_DAYS = 95

_access_token: str = ""


def get_app_id() -> str:
    return os.environ.get("FYERS_APP_ID", "")


def get_secret() -> str:
    return os.environ.get("FYERS_SECRET", "")


def _load_token() -> str:
    global _access_token
    if _access_token:
        return _access_token
    if TOKEN_FILE.exists():
        try:
            data = json.loads(TOKEN_FILE.read_text())
            token = data.get("access_token", "")
            saved_at = data.get("saved_at", "")
            if token and saved_at:
                saved_date = saved_at[:10]
                today = datetime.now(IST).strftime("%Y-%m-%d")
                if saved_date == today:
                    _access_token = token
                    return token
                else:
                    log.info("Fyers token expired (saved %s, today %s)", saved_date, today)
        except Exception as e:
            log.warning("Failed to load Fyers token: %s", e)
    env_token = os.environ.get("FYERS_ACCESS_TOKEN", "")
    if env_token:
        _access_token = env_token
    return _access_token


def save_token(access_token: str):
    global _access_token
    _access_token = access_token
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TOKEN_FILE.write_text(json.dumps({
        "access_token": access_token,
        "saved_at": datetime.now(IST).isoformat(),
    }))
    log.info("Fyers access token saved")


def generate_auth_url() -> str:
    app_id = get_app_id()
    secret = get_secret()
    if not app_id or not secret:
        return ""
    try:
        from fyers_apiv3 import fyersModel
        session = fyersModel.SessionModel(
            client_id=app_id,
            redirect_uri=REDIRECT_URI,
            response_type="code",
            state="vorderblock",
            secret_key=secret,
            grant_type="authorization_code",
        )
        return session.generate_authcode()
    except Exception as e:
        log.error("Failed to generate Fyers auth URL: %s", e)
        return ""


def auto_login() -> dict:
    """Headless login: TOTP -> PIN -> auth code -> access token. No browser needed.
    Requires: FYERS_APP_ID, FYERS_SECRET, FYERS_FY_ID, FYERS_PIN, FYERS_TOTP_SECRET
    """
    import requests
    import hashlib
    from urllib.parse import urlparse, parse_qs

    app_id_raw = get_app_id()  # e.g. "0F735HWKM7-100"
    secret = get_secret()
    fy_id = os.environ.get("FYERS_FY_ID", "")
    pin = os.environ.get("FYERS_PIN", "")
    totp_secret = os.environ.get("FYERS_TOTP_SECRET", "")

    if not app_id_raw or not secret or not fy_id or not pin:
        return {"error": "Missing env vars: FYERS_APP_ID, FYERS_SECRET, FYERS_FY_ID, FYERS_PIN"}
    if not totp_secret:
        return {"error": "FYERS_TOTP_SECRET required for auto-login. Enable TOTP on Fyers and set the secret."}

    if "-" in app_id_raw:
        app_id, app_type = app_id_raw.rsplit("-", 1)
    else:
        app_id, app_type = app_id_raw, "100"

    BASE = "https://api-t2.fyers.in/vagator/v2"
    BASE2 = "https://api-t1.fyers.in/api/v3"

    try:
        # Step 1: Send login OTP request
        r1 = requests.post(f"{BASE}/send_login_otp", json={"fy_id": fy_id, "app_id": "2"})
        if r1.status_code != 200:
            return {"error": f"Step 1 (send_login_otp) failed ({r1.status_code}): {r1.text[:200]}"}
        request_key = r1.json().get("request_key", "")
        if not request_key:
            return {"error": f"No request_key in step 1: {r1.text[:200]}"}
        log.info("Fyers auto-login step 1 OK")

        # Step 2: Generate and verify TOTP (replaces SMS OTP)
        try:
            import pyotp
        except ImportError:
            return {"error": "pip install pyotp - required for TOTP auto-login"}
        totp_code = pyotp.TOTP(totp_secret).now()
        r2 = requests.post(f"{BASE}/verify_otp", json={"request_key": request_key, "otp": totp_code})
        if r2.status_code != 200:
            return {"error": f"Step 2 (verify_totp) failed ({r2.status_code}): {r2.text[:200]}"}
        request_key2 = r2.json().get("request_key", "")
        if not request_key2:
            return {"error": f"No request_key in step 2: {r2.text[:200]}"}
        log.info("Fyers auto-login step 2 OK (TOTP verified)")

        # Step 3: Verify PIN
        r3 = requests.post(f"{BASE}/verify_pin", json={
            "request_key": request_key2,
            "identity_type": "pin",
            "identifier": pin,
        })
        if r3.status_code != 200:
            return {"error": f"Step 3 (verify_pin) failed ({r3.status_code}): {r3.text[:200]}"}
        trade_token = r3.json().get("data", {}).get("access_token", "")
        if not trade_token:
            return {"error": f"No access_token in step 3: {r3.text[:200]}"}
        log.info("Fyers auto-login step 3 OK (PIN verified)")

        # Step 4: Get auth code
        r4 = requests.post(f"{BASE2}/token", json={
            "fyers_id": fy_id,
            "app_id": app_id,
            "redirect_uri": REDIRECT_URI,
            "appType": app_type,
            "code_challenge": "",
            "state": "vorderblock",
            "scope": "",
            "nonce": "",
            "response_type": "code",
            "create_cookie": True,
        }, headers={"Authorization": f"Bearer {trade_token}"})
        if r4.status_code != 308:
            return {"error": f"Step 4 (token) failed ({r4.status_code}): {r4.text[:200]}"}
        redirect_url = r4.json().get("Url", "")
        if not redirect_url:
            return {"error": f"No Url in step 4: {r4.text[:200]}"}
        auth_code = parse_qs(urlparse(redirect_url).query).get("auth_code", [""])[0]
        if not auth_code:
            return {"error": f"No auth_code in redirect: {redirect_url[:100]}"}
        log.info("Fyers auto-login step 4 OK (auth code received)")

        # Step 5: Validate auth code -> final API access token
        app_id_hash = hashlib.sha256(f"{app_id}-{app_type}:{secret}".encode()).hexdigest()
        r5 = requests.post(f"{BASE2}/validate-authcode", json={
            "grant_type": "authorization_code",
            "appIdHash": app_id_hash,
            "code": auth_code,
        })
        if r5.status_code != 200:
            return {"error": f"Step 5 (validate-authcode) failed ({r5.status_code}): {r5.text[:200]}"}
        final_token = r5.json().get("access_token", "")
        if not final_token:
            return {"error": f"No access_token in step 5: {r5.text[:200]}"}

        save_token(final_token)
        log.info("Fyers auto-login complete")
        return {"ok": True, "message": "Fyers auto-login successful"}

    except Exception as e:
        log.error("Fyers auto-login failed: %s", e, exc_info=True)
        return {"error": str(e)}


def exchange_auth_code(auth_code: str) -> dict:
    app_id = get_app_id()
    secret = get_secret()
    if not app_id or not secret:
        return {"error": "FYERS_APP_ID/FYERS_SECRET not set"}
    try:
        from fyers_apiv3 import fyersModel
        session = fyersModel.SessionModel(
            client_id=app_id,
            redirect_uri=REDIRECT_URI,
            response_type="code",
            state="vorderblock",
            secret_key=secret,
            grant_type="authorization_code",
        )
        session.set_token(auth_code)
        response = session.generate_token()
        if response.get("s") == "ok" and response.get("access_token"):
            save_token(response["access_token"])
            return {"ok": True, "message": "Fyers connected"}
        else:
            return {"error": response.get("message", "Token generation failed")}
    except Exception as e:
        return {"error": str(e)}


def is_authenticated() -> bool:
    return bool(_load_token())


def _get_client():
    token = _load_token()
    app_id = get_app_id() or os.environ.get("FYERS_CLIENT_ID", "")
    if not app_id or not token:
        return None
    try:
        from fyers_apiv3 import fyersModel
        return fyersModel.FyersModel(
            client_id=app_id, is_async=False,
            token=token, log_path=""
        )
    except Exception as e:
        log.error("Fyers client init failed: %s", e)
        return None


def fetch_5m_fyers(symbol: str, days_back: int = 365) -> pd.DataFrame | None:
    """Fetch 5m candles from Fyers in 95-day chunks, up to days_back days."""
    fyers = _get_client()
    if fyers is None:
        log.error("Fyers not configured. Set FYERS_CLIENT_ID and FYERS_ACCESS_TOKEN env vars.")
        return None

    fyers_sym = f"NSE:{symbol}-EQ"
    end_date = date.today()
    start_date = end_date - timedelta(days=days_back)

    all_rows = []
    chunk_start = start_date

    while chunk_start < end_date:
        chunk_end = min(chunk_start + timedelta(days=CHUNK_DAYS), end_date)
        data = {
            "symbol": fyers_sym,
            "resolution": "5",
            "date_format": "1",
            "range_from": chunk_start.strftime("%Y-%m-%d"),
            "range_to": chunk_end.strftime("%Y-%m-%d"),
            "cont_flag": "1",
        }

        try:
            response = fyers.history(data=data)
            if response.get("s") != "ok":
                log.warning("Fyers error for %s chunk %s-%s: %s",
                            symbol, chunk_start, chunk_end, response.get("message", "unknown"))
                chunk_start = chunk_end + timedelta(days=1)
                time.sleep(0.5)
                continue

            candles = response.get("candles", [])
            for c in candles:
                all_rows.append({
                    "timestamp": int(c[0]),
                    "open": float(c[1]),
                    "high": float(c[2]),
                    "low": float(c[3]),
                    "close": float(c[4]),
                    "volume": int(c[5]),
                    "date": datetime.fromtimestamp(int(c[0]), tz=IST).strftime("%Y-%m-%d"),
                })
        except Exception as e:
            log.error("Fyers fetch failed for %s: %s", symbol, e)

        chunk_start = chunk_end + timedelta(days=1)
        time.sleep(0.3)

    if not all_rows:
        return None
    return pd.DataFrame(all_rows)


def fetch_quotes_fyers(symbols: list[str]) -> dict:
    """Fetch live quotes for multiple symbols. Returns {symbol: {ltp, open, high, low, volume, prev_close, change_pct, change_pts}}."""
    fyers = _get_client()
    if fyers is None:
        return {}

    MAX_PER_CALL = 50
    result = {}
    for i in range(0, len(symbols), MAX_PER_CALL):
        batch = symbols[i:i + MAX_PER_CALL]
        sym_str = ",".join(f"NSE:{s}-EQ" for s in batch)
        try:
            resp = fyers.quotes(data={"symbols": sym_str})
            if resp.get("s") != "ok":
                log.warning("Fyers quotes error: %s", resp.get("message", ""))
                continue
            for item in resp.get("d", []):
                v = item.get("v", {})
                raw_sym = item.get("n", "")
                sym = raw_sym.replace("NSE:", "").replace("-EQ", "")
                if not sym:
                    continue
                result[sym] = {
                    "ltp": v.get("lp", 0),
                    "open": v.get("open_price", 0),
                    "high": v.get("high_price", 0),
                    "low": v.get("low_price", 0),
                    "volume": v.get("volume", 0),
                    "prev_close": v.get("prev_close_price", 0),
                    "change_pct": v.get("ch", 0) / v.get("prev_close_price", 1) * 100 if v.get("prev_close_price") else 0,
                    "change_pts": v.get("ch", 0),
                }
        except Exception as e:
            log.error("Fyers quotes batch failed: %s", e)
        if i + MAX_PER_CALL < len(symbols):
            time.sleep(0.1)

    return result


def fetch_chart_fyers(symbol: str, resolution: str = "5", days_back: int = 15) -> pd.DataFrame | None:
    """Fetch intraday candles for a single stock from Fyers. Returns DataFrame with timestamp,open,high,low,close,volume."""
    fyers = _get_client()
    if fyers is None:
        return None

    fyers_sym = f"NSE:{symbol}-EQ"
    end_date = date.today()
    start_date = end_date - timedelta(days=days_back)

    try:
        resp = fyers.history(data={
            "symbol": fyers_sym,
            "resolution": resolution,
            "date_format": "1",
            "range_from": start_date.strftime("%Y-%m-%d"),
            "range_to": end_date.strftime("%Y-%m-%d"),
            "cont_flag": "1",
        })
        if resp.get("s") != "ok":
            log.warning("Fyers chart error for %s: %s", symbol, resp.get("message", ""))
            return None

        candles = resp.get("candles", [])
        if not candles:
            return None

        rows = []
        for c in candles:
            rows.append({
                "timestamp": int(c[0]),
                "open": float(c[1]),
                "high": float(c[2]),
                "low": float(c[3]),
                "close": float(c[4]),
                "volume": int(c[5]),
            })
        return pd.DataFrame(rows)
    except Exception as e:
        log.error("Fyers chart fetch failed for %s: %s", symbol, e)
        return None


def backfill_fyers(symbol: str, days_back: int = 365) -> dict:
    """Backfill a symbol with Fyers data, merging with existing Yahoo data."""
    new_df = fetch_5m_fyers(symbol, days_back=days_back)
    if new_df is None or len(new_df) == 0:
        return {"symbol": symbol, "status": "no_data", "added": 0}

    csv_path = DATA_DIR / f"{symbol}.csv"
    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        existing_ts = set(existing["timestamp"].values)
        to_add = new_df[~new_df["timestamp"].isin(existing_ts)]
        combined = pd.concat([existing, to_add], ignore_index=True)
        combined = combined.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    else:
        combined = new_df.sort_values("timestamp").reset_index(drop=True)
        to_add = new_df

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_csv(csv_path, index=False)

    return {
        "symbol": symbol,
        "status": "updated",
        "added": len(to_add),
        "total": len(combined),
        "days": combined["date"].nunique(),
        "first": combined["date"].min(),
        "last": combined["date"].max(),
    }


def backfill_all_fyers(symbols: list[str] | None = None, days_back: int = 365) -> list[dict]:
    """Backfill all symbols from Fyers."""
    if symbols is None:
        symbols = ALL_SYMBOLS
    results = []
    total = len(symbols)
    for i, sym in enumerate(symbols):
        if (i + 1) % 10 == 0 or i == 0:
            print(f"[{i+1}/{total}] {sym}...", flush=True)
        try:
            r = backfill_fyers(sym, days_back=days_back)
            results.append(r)
        except Exception as e:
            results.append({"symbol": sym, "status": "error", "error": str(e)})
        time.sleep(0.2)
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    args = sys.argv[1:]

    if "--status" in args:
        fyers = _get_client()
        if fyers is None:
            print("Fyers NOT configured.")
            print("Set env vars: FYERS_CLIENT_ID, FYERS_ACCESS_TOKEN")
            print("\nTo get these:")
            print("  1. Create free account at https://fyers.in")
            print("  2. Create API app at https://myapi.fyers.in/dashboard")
            print("  3. Generate access token (expires daily at 6:30 AM IST)")
        else:
            profile = fyers.get_profile()
            if profile.get("s") == "ok":
                print(f"Fyers connected: {profile.get('data', {}).get('name', 'Unknown')}")
            else:
                print(f"Fyers auth failed: {profile.get('message', 'unknown error')}")
                print("Token may be expired - regenerate at https://myapi.fyers.in/dashboard")
    elif "--backfill" in args:
        syms = [a for a in args if a != "--backfill" and not a.startswith("--")]
        days = 365
        for a in args:
            if a.startswith("--days="):
                days = int(a.split("=")[1])
        if syms:
            results = backfill_all_fyers(syms, days_back=days)
        else:
            results = backfill_all_fyers(days_back=days)
        ok = sum(1 for r in results if r["status"] == "updated")
        total_added = sum(r.get("added", 0) for r in results)
        print(f"\nFyers backfill: {ok}/{len(results)} updated, {total_added:,} candles added")
    else:
        print("Usage:")
        print("  python -m engine.fyers_fetcher --status")
        print("  python -m engine.fyers_fetcher --backfill")
        print("  python -m engine.fyers_fetcher --backfill RELIANCE --days=180")
