"""Daily usage limits, kept in memory (reset when the server restarts)."""
import os
import threading
from datetime import date


class DailyLimiter:
    def __init__(self, per_ip=None, total=None):
        self.per_ip = int(os.getenv("DAILY_LIMIT_PER_IP", 5)) if per_ip is None else per_ip
        self.total = int(os.getenv("DAILY_LIMIT_TOTAL", 100)) if total is None else total
        self.lock = threading.Lock()
        self.day, self.counts, self.used = date.today(), {}, 0

    def _roll(self):
        if self.day != date.today():
            self.day, self.counts, self.used = date.today(), {}, 0

    def take(self, key):
        """Count one request. Returns None if allowed, else the reason it is refused."""
        with self.lock:
            self._roll()
            if self.total and self.used >= self.total:
                return "site"
            if self.per_ip and self.counts.get(key, 0) >= self.per_ip:
                return "user"
            self.counts[key] = self.counts.get(key, 0) + 1
            self.used += 1
            return None

    def refund(self, key):
        with self.lock:
            if self.counts.get(key):
                self.counts[key] -= 1
                self.used -= 1

    def remaining(self, key):
        with self.lock:
            self._roll()
            return max(0, self.per_ip - self.counts.get(key, 0)) if self.per_ip else None
