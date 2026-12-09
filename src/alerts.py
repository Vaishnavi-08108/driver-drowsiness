"""Opt-in Telegram notification transport for stationary experiments."""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from urllib.request import Request, urlopen

class AlertSender:
    def __init__(self, cooldown=120, clock=time.monotonic, token=None, chats=None):
        self.token = token
        self.chats = chats
        self.cooldown = cooldown
        self.clock = clock
        self.last_attempt = float("-inf")
        self._lock = Lock()
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._pending = None

    def submit(self, *, consent=False, location=None):
        if not consent:
            return 'disabled'
        with self._lock:
            if self._pending is not None:
                return 'pending'
            if self.clock() - self.last_attempt < self.cooldown:
                return 'cooldown'
            self._pending = self._executor.submit(self.send, consent=True, location=location)
            return 'queued'

    def poll(self):
        with self._lock:
            if self._pending is None or not self._pending.done():
                return None
            result = self._pending.result()
            self._pending = None
            return result

    def send(self, *, consent=False, location=None, test=False):
        if not consent:
            return "disabled"
        token = self.token or os.environ.get("DRIVEGUARD_TELEGRAM_TOKEN")
        chats = list(dict.fromkeys(x.strip() for x in (self.chats if self.chats is not None else os.environ.get('DRIVEGUARD_TELEGRAM_CHAT_ID', '').split(',')) if x.strip()))[:5]
        now = self.clock()
        if now - self.last_attempt < self.cooldown:
            return "cooldown"
        self.last_attempt = now
        if not token or not chats:
            return "not configured"
        message = 'DriveGuard test notification (not an emergency).' if test else 'DriveGuard experimental fatigue indicator triggered. Please check in when safe.'
        if location is not None:
            lat, lon = location
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                return 'invalid location'
            message += f' User-provided location (not live GPS): https://maps.google.com/?q={lat},{lon}'
        sent = 0
        for chat in chats:
            payload = json.dumps({"chat_id": chat, "text": message}).encode()
            try:
                req = Request("https://api.telegram.org/bot" + token + "/sendMessage", data=payload, headers={"Content-Type": "application/json"})
                with urlopen(req, timeout=5) as response:
                    sent += bool(json.load(response).get("ok"))
            except Exception:
                continue
        return "sent" if sent == len(chats) else "partial delivery" if sent else "failed"
