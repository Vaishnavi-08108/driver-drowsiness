"""Opt-in Telegram notification transport for stationary experiments."""
import json
import uuid
from datetime import datetime, timezone, timedelta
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

    def submit(self, *, consent=False, location=None, snapshot=None):
        if not consent:
            return 'disabled'
        with self._lock:
            if self._pending is not None:
                return 'pending'
            if self.clock() - self.last_attempt < self.cooldown:
                return 'cooldown'
            self._pending = self._executor.submit(self.send, consent=True, location=location, snapshot=snapshot)
            return 'queued'

    def poll(self):
        with self._lock:
            if self._pending is None or not self._pending.done():
                return None
            result = self._pending.result()
            self._pending = None
            return result

    def send(self, *, consent=False, location=None, test=False, snapshot=None):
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
        message = 'DriveGuard test notification (not an emergency).' if test else '🚨 DriveGuard Emergency SOS\nDriver continues to show signs of drowsiness even after alerts. Please check on the driver immediately and encourage them to stop safely.'
        if location is not None:
            lat, lon = location
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                return 'invalid location'
            message += f' Latest supplied location (verify freshness): https://maps.google.com/?q={lat},{lon}'
        message += '\nTime: ' + datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime('%d %b %Y, %I:%M:%S %p IST')
        sent = 0
        photos = 0
        errors = []
        for chat in chats:
            payload = json.dumps({"chat_id": chat, "text": message}).encode()
            try:
                req = Request("https://api.telegram.org/bot" + token + "/sendMessage", data=payload, headers={"Content-Type": "application/json"})
                if snapshot:
                    boundary = uuid.uuid4().hex
                    parts = []
                    for key, value in (("chat_id", chat), ("caption", message)):
                        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n{value}\r\n".encode())
                    parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"photo\"; filename=\"driver.jpg\"\r\nContent-Type: image/jpeg\r\n\r\n".encode() + snapshot + b"\r\n")
                    parts.append(f"--{boundary}--\r\n".encode())
                    req = Request("https://api.telegram.org/bot" + token + "/sendPhoto", data=b"".join(parts), headers={"Content-Type": "multipart/form-data; boundary=" + boundary})
                with urlopen(req, timeout=10) as response:
                    ok = bool(json.load(response).get("ok"))
                    sent += ok
                    photos += bool(ok and snapshot)
                    if not ok:
                        errors.append("Telegram rejected request")
            except Exception as exc:
                errors.append("HTTP " + str(exc.code) if hasattr(exc, "code") else type(exc).__name__)
                if snapshot:
                    try:
                        fallback = Request("https://api.telegram.org/bot" + token + "/sendMessage", data=payload, headers={"Content-Type": "application/json"})
                        with urlopen(fallback, timeout=10) as response:
                            sent += bool(json.load(response).get("ok"))
                    except Exception as fallback_exc:
                        errors.append("HTTP " + str(fallback_exc.code) if hasattr(fallback_exc, "code") else type(fallback_exc).__name__)
        if sent == len(chats) and (not snapshot or photos == sent):
            return "sent"
        return f"{sent}/{len(chats)} delivered; {photos} photos; " + ", ".join(dict.fromkeys(errors))
