#!/usr/bin/env python3
"""
auto_login_hft.py — Zerodha auto-login with token freshness check.
Kite access tokens expire at 6am IST every day.
Call load_or_refresh_token() at bot startup — it handles everything.
"""

import os
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pyotp
from kiteconnect import KiteConnect
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.chrome.service import Service

import config_hft  # sets all os.environ keys

USER_ID    = os.environ["ZERODHA_USER_ID"]
PASSWORD   = os.environ["ZERODHA_PASSWORD"]
TOTP_KEY   = os.environ["ZERODHA_TOTP_KEY"]
API_KEY    = os.environ["KITE_API_KEY"]
API_SECRET = os.environ["KITE_API_SECRET"]

ACCESS_TOKEN_FILE = Path("access_token.txt")
IST = timezone(timedelta(hours=5, minutes=30))


# ─────────────────────────────────────────────────────────────────────────────
# TOKEN FRESHNESS CHECK
# ─────────────────────────────────────────────────────────────────────────────

def is_token_fresh() -> bool:
    """
    Returns True if access_token.txt exists AND was written after today's 6am IST.
    Kite tokens expire at ~6am IST each day.
    """
    if not ACCESS_TOKEN_FILE.exists():
        return False
    content = ACCESS_TOKEN_FILE.read_text().strip()
    if not content:
        return False

    now_ist       = datetime.now(IST)
    today_6am_ist = now_ist.replace(hour=6, minute=0, second=0, microsecond=0)

    mtime     = datetime.fromtimestamp(ACCESS_TOKEN_FILE.stat().st_mtime, tz=IST)
    is_fresh  = mtime >= today_6am_ist

    if not is_fresh:
        print(f"⚠️  Token last written at {mtime.strftime('%H:%M IST')} — older than today 06:00 IST, needs refresh")
    else:
        print(f"✅ Token is fresh (written {mtime.strftime('%H:%M IST')})")
    return is_fresh


def validate_token_live(token: str) -> bool:
    """
    Makes a lightweight Kite API call to confirm token is actually valid.
    Returns False if the session has been invalidated server-side.
    """
    try:
        kite = KiteConnect(api_key=API_KEY)
        kite.set_access_token(token)
        kite.profile()   # minimal call; raises on bad token
        return True
    except Exception as e:
        print(f"⚠️  Token validation failed: {e}")
        return False


# ─────────────────────────────────────────────────────────────────────────────
# SELENIUM LOGIN
# ─────────────────────────────────────────────────────────────────────────────

def _build_driver():
    options = webdriver.ChromeOptions()
    options.add_argument("--headless")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-gpu")
    options.add_argument("--window-size=1280,800")
    return webdriver.Chrome(
        service=Service(ChromeDriverManager().install()),
        options=options,
    )


def auto_login() -> str | None:
    """Performs full Selenium login and returns a fresh access token, or None on failure."""
    kite      = KiteConnect(api_key=API_KEY)
    login_url = kite.login_url()
    driver    = _build_driver()
    wait      = WebDriverWait(driver, 20)

    try:
        print("Opening Zerodha login...")
        driver.get(login_url)
        time.sleep(2)

        wait.until(EC.presence_of_element_located((By.ID, "userid")))
        driver.find_element(By.ID, "userid").send_keys(USER_ID)
        driver.find_element(By.ID, "password").send_keys(PASSWORD)
        driver.find_element(By.XPATH, '//button[@type="submit"]').click()
        print("Credentials submitted, waiting for TOTP...")
        time.sleep(3)

        totp = pyotp.TOTP(TOTP_KEY).now()
        # Note: TOTP intentionally NOT logged — it is a one-time credential.

        totp_selectors = [
            (By.XPATH, '//input[@autocomplete="one-time-code"]'),
            (By.XPATH, '//input[@type="number"]'),
            (By.XPATH, '//input[@maxlength="6"]'),
        ]
        totp_input = None
        for by, sel in totp_selectors:
            try:
                totp_input = wait.until(EC.presence_of_element_located((by, sel)))
                break
            except Exception:
                continue

        if totp_input is None:
            raise RuntimeError("TOTP input not found")

        totp_input.clear()
        totp_input.send_keys(totp)
        time.sleep(1)

        try:
            btn = driver.find_element(By.XPATH, '//button[@type="submit"]')
            if btn.is_enabled():
                btn.click()
        except Exception:
            pass

        time.sleep(4)
        url = driver.current_url
        if "request_token=" not in url:
            time.sleep(3)
            url = driver.current_url

        if "request_token=" not in url:
            raise ValueError(f"No request_token in URL: {url[:100]}")

        request_token = url.split("request_token=")[1].split("&")[0]
        print(f"Request token: {request_token[:10]}...")

        data         = kite.generate_session(request_token, api_secret=API_SECRET)
        access_token = data["access_token"]

        ACCESS_TOKEN_FILE.write_text(access_token)
        ACCESS_TOKEN_FILE.chmod(0o600)

        print("✅ Login successful!")
        return access_token

    except Exception as e:
        print(f"❌ Login failed: {e}")
        try:
            driver.save_screenshot("login_debug.png")
        except Exception:
            pass
        return None
    finally:
        try:
            driver.quit()
        except Exception:
            pass


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ENTRY: load or refresh token
# ─────────────────────────────────────────────────────────────────────────────

def load_or_refresh_token() -> str:
    """
    Smart token loader:
    1. If access_token.txt is fresh (after today 6am IST) → validate live → use it.
    2. If stale or missing → auto-login via Selenium → write new token → return it.
    Raises RuntimeError if login ultimately fails.
    """
    if is_token_fresh():
        token = ACCESS_TOKEN_FILE.read_text().strip()
        if validate_token_live(token):
            print(f"✅ Reusing fresh token: {token[:8]}...")
            return token
        print("Token file is fresh but Kite rejected it — re-logging in")

    print("🔄 Token stale or missing — starting auto-login...")
    token = auto_login()
    if not token:
        raise RuntimeError("Auto-login failed. Check credentials or run manually.")
    return token


def load_access_token() -> str:
    """Legacy compatibility shim — prefer load_or_refresh_token()."""
    if not ACCESS_TOKEN_FILE.exists():
        raise RuntimeError(f"{ACCESS_TOKEN_FILE} not found. Run auto_login_hft.py first.")
    token = ACCESS_TOKEN_FILE.read_text().strip()
    if not token:
        raise RuntimeError(f"{ACCESS_TOKEN_FILE} is empty.")
    return token


if __name__ == "__main__":
    result = load_or_refresh_token()
    print(f"Token: {result[:10]}...")
