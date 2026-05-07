"""
Telegram notifications for missing tools.

Only notifies on state changes (missing tools changed, or all tools returned).
Rate-limited to 60s between notifications. Thread-safe.
"""

import os
import time
import threading
import requests

_lock = threading.Lock()
_last_missing = None  # set or None (never notified)
_last_notify_time = 0
_RATE_LIMIT = 60  # seconds


def is_configured():
    return bool(os.environ.get("TELEGRAM_BOT_TOKEN") and os.environ.get("TELEGRAM_CHAT_ID"))


def _send_message(text):
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    chat_id = os.environ["TELEGRAM_CHAT_ID"]
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        resp = requests.post(url, data={"chat_id": chat_id, "text": text, "parse_mode": "HTML"}, timeout=10)
        if not resp.ok:
            print(f"[notify] sendMessage failed: {resp.status_code} {resp.text[:200]}", flush=True)
    except Exception as e:
        print(f"[notify] sendMessage error: {e}", flush=True)


def _send_photo(image_path, caption):
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    chat_id = os.environ["TELEGRAM_CHAT_ID"]
    url = f"https://api.telegram.org/bot{token}/sendPhoto"
    try:
        with open(image_path, "rb") as photo:
            resp = requests.post(
                url,
                data={"chat_id": chat_id, "caption": caption, "parse_mode": "HTML"},
                files={"photo": photo},
                timeout=30,
            )
        if not resp.ok:
            print(f"[notify] sendPhoto failed: {resp.status_code} {resp.text[:200]}", flush=True)
    except Exception as e:
        print(f"[notify] sendPhoto error: {e}", flush=True)


def notify_missing_tools(missing_tools, image_path=None, source=""):
    """
    Notify via Telegram if the set of missing tools has changed.

    Args:
        missing_tools: list of missing tool names
        image_path: optional path to image to attach
        source: label like "manual scan" or "lid monitor"
    """
    if not is_configured():
        return

    global _last_missing, _last_notify_time

    current_missing = set(missing_tools) if missing_tools else set()

    with _lock:
        # First call: always notify (startup status report)
        if _last_missing is None:
            _last_missing = current_missing
            _last_notify_time = time.time()
            is_first_call = True
        else:
            is_first_call = False

            # No change in state
            if current_missing == _last_missing:
                return

            # Rate limit
            now = time.time()
            if now - _last_notify_time < _RATE_LIMIT:
                return

            prev_missing = _last_missing
            _last_missing = current_missing
            _last_notify_time = now

    src = f" ({source})" if source else ""

    if is_first_call:
        # Startup message — always send with photo
        if current_missing:
            names = ", ".join(t.replace("_", " ").title() for t in sorted(current_missing))
            text = f"<b>Tools missing{src}:</b> {names}"
        else:
            text = f"<b>All tools accounted for{src}</b>"
        if image_path and os.path.exists(image_path):
            _send_photo(image_path, text)
        else:
            _send_message(text)
        print(f"[notify] Sent: {text[:100]}", flush=True)
        return

    # Compute what changed
    newly_missing = current_missing - prev_missing
    newly_returned = prev_missing - current_missing

    # Build message
    parts = []
    if newly_missing:
        names = ", ".join(t.replace("_", " ").title() for t in sorted(newly_missing))
        parts.append(f"<b>Tools missing{src}:</b> {names}")
    if newly_returned and current_missing:
        names = ", ".join(t.replace("_", " ").title() for t in sorted(newly_returned))
        parts.append(f"<b>Tool returned{src}:</b> {names}")
    if not current_missing and prev_missing:
        parts.append(f"<b>All tools returned{src}</b>")
    text = "\n".join(parts)

    if image_path and os.path.exists(image_path):
        _send_photo(image_path, text)
    else:
        _send_message(text)

    print(f"[notify] Sent: {text[:100]}", flush=True)


def notify_claude_result(result, image_path=None):
    """Send Claude check result to Telegram."""
    if not is_configured():
        return
    if not result or result.get("error"):
        return

    parts = ["<b>Claude's Opinion</b>"]
    if result.get("missing"):
        names = ", ".join(result["missing"])
        parts.append(f"<b>Missing:</b> {names}")
    if result.get("detected"):
        names = ", ".join(result["detected"])
        parts.append(f"<b>Detected:</b> {names}")
    if result.get("extra"):
        names = ", ".join(result["extra"])
        parts.append(f"<b>Also spotted:</b> {names}")
    if result.get("notes"):
        parts.append(f"\n{result['notes']}")

    text = "\n".join(parts)

    if image_path and os.path.exists(image_path):
        _send_photo(image_path, text)
    else:
        _send_message(text)

    print(f"[notify] Claude result sent: {text[:100]}", flush=True)
