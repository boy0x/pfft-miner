"""
Telegram notifier for PFFT Miner.

Minimal, dependency-free Telegram Bot API client used by both
``pfft_miner.py`` and ``pfft_gpu_miner.py``.

Configuration (read from environment / .env):

    TELEGRAM_BOT_TOKEN          Bot token from @BotFather (required to enable)
    TELEGRAM_CHAT_ID            Target chat / channel / user ID (required to enable)
    TELEGRAM_NOTIFY_LEVEL       one of: all, important, errors  (default: important)
    TELEGRAM_DISABLE_PREVIEW    "1"/"true" to disable link previews (default: "1")
    TELEGRAM_TIMEOUT            Request timeout in seconds (default: 10)

Notification levels:

    all         every event (start, status, pow solved, mint, error, stop)
    important   start, mint success, mint failed, milestones, error, stop  (default)
    errors      only errors and stop

The notifier never raises. If the bot token / chat id is missing, every call
is a silent no-op so existing users get zero behaviour change.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request

_LEVELS = {"all": 3, "important": 2, "errors": 1, "off": 0}


def _level_value(name: str) -> int:
    return _LEVELS.get(name.strip().lower(), _LEVELS["important"])


def _bool_env(value: str, default: bool = False) -> bool:
    if not value:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


class TelegramNotifier:
    """Send Telegram notifications via the Bot API."""

    API_BASE = "https://api.telegram.org"

    def __init__(
        self,
        token: str = "",
        chat_id: str = "",
        level: str = "important",
        disable_preview: bool = True,
        timeout: float = 10.0,
    ) -> None:
        self.token = (token or "").strip()
        self.chat_id = (chat_id or "").strip()
        self.level = _level_value(level)
        self.disable_preview = disable_preview
        self.timeout = timeout
        self._warned = False

    @classmethod
    def from_env(cls) -> "TelegramNotifier":
        return cls(
            token=os.environ.get("TELEGRAM_BOT_TOKEN", ""),
            chat_id=os.environ.get("TELEGRAM_CHAT_ID", ""),
            level=os.environ.get("TELEGRAM_NOTIFY_LEVEL", "important"),
            disable_preview=_bool_env(
                os.environ.get("TELEGRAM_DISABLE_PREVIEW", "1"), default=True
            ),
            timeout=float(os.environ.get("TELEGRAM_TIMEOUT", "10") or 10),
        )

    @property
    def enabled(self) -> bool:
        return bool(self.token) and bool(self.chat_id) and self.level > 0

    def _allows(self, event_level: str) -> bool:
        return self.enabled and _level_value(event_level) <= self.level

    def send(self, text: str, *, level: str = "important") -> bool:
        """
        Send a Telegram message. Returns True if the API accepted the message.

        Failures (network down, bad token, etc.) are swallowed so the miner
        loop is never affected. The first failure is logged to stdout so the
        operator knows Telegram is misconfigured.
        """
        if not self._allows(level):
            return False

        url = f"{self.API_BASE}/bot{self.token}/sendMessage"
        payload = {
            "chat_id": self.chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": self.disable_preview,
        }
        data = urllib.parse.urlencode(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                parsed = json.loads(body) if body else {}
                if not parsed.get("ok", False):
                    self._warn(f"Telegram API returned not ok: {body[:200]}")
                    return False
                return True
        except urllib.error.HTTPError as exc:
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                err_body = ""
            self._warn(f"Telegram HTTP {exc.code}: {err_body[:200]}")
            return False
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            self._warn(f"Telegram send failed: {exc}")
            return False

    def _warn(self, msg: str) -> None:
        if not self._warned:
            print(f"  ⚠️  {msg}")
            self._warned = True


def html_escape(text: object) -> str:
    """Escape a value so it is safe inside a Telegram HTML message."""
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def short_addr(addr: str) -> str:
    addr = str(addr)
    if len(addr) <= 12:
        return addr
    return f"{addr[:6]}...{addr[-4:]}"


def _load_env_file() -> None:
    """Load .env from the script directory so the CLI tester works standalone."""
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


if __name__ == "__main__":
    # Quick test: `python3 telegram_notifier.py` sends a test message.
    _load_env_file()
    n = TelegramNotifier.from_env()
    if not n.enabled:
        print("Telegram is NOT configured.")
        print(
            "Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env, "
            "then re-run this script."
        )
        raise SystemExit(1)

    print(
        f"Sending test message to chat_id={n.chat_id} "
        f"(level={os.environ.get('TELEGRAM_NOTIFY_LEVEL', 'important')})..."
    )
    ok = n.send(
        "\U0001f9ea <b>PFFT Miner Telegram test</b>\n"
        "If you see this, the notifier is wired up correctly.",
        level="errors",
    )
    print("OK" if ok else "FAILED — check the warning above for details.")
    raise SystemExit(0 if ok else 2)
