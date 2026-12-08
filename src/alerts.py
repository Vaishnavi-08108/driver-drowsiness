"""Opt-in Telegram notification transport for stationary experiments."""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from urllib.request import Request, urlopen

class AlertSender:
    def __init__(self, cooldown=120, clock=time.monotonic):
        self.cooldown = cooldown
        self.clock = clock
        self.last_attempt = float("-inf")
        self._lock = Lock()
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._pending = None

    def submit(self, *, consent=False):
        if not consent:
            return 'disabled'
        with self._lock:
            if self._pending is not None and not self._pending.done():
                return 'pending'
            if self.clock() - self.last_attempt < self.cooldown:
                return 'cooldown'
            self._pending = self._executor.submit(self.send, consent=True)
            return 'queued'

    def poll(self):
        with self._lock:
            if self._pending is None or not self._pending.done():
                return None
            result = self._pending.result()
            self._pending = None
            return result

    def send(self, *, consent=False):
        if not consent:
            return "disabled"
        token = os.environ.get("DRIVEGUARD_TELEGRAM_TOKEN")
        chat = os.environ.get("DRIVEGUARD_TELEGRAM_CHAT_ID")
        if not token or not chat:
            return "not configured"
        now = self.clock()
        if now - self.last_attempt < self.cooldown:
            return "cooldown"
        self.last_attempt = now
        payload = json.dumps({"chat_id": chat, "text": "DriveGuard experimental fatigue indicator triggered. Please check in when safe."}).encode()
        try:
            req = Request("https://api.telegram.org/bot" + token + "/sendMessage", data=payload, headers={"Content-Type": "application/json"})
            with urlopen(req, timeout=5) as response:
                return "sent" if json.load(response).get("ok") else "failed"
        except Exception:
            return "failed"
