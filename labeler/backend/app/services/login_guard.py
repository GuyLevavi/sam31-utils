"""First-admin setup and password guessing: what stands between a labeler that others can reach and its accounts."""
import ipaddress
import math
import secrets
import threading
import time


def is_local(host: str | None) -> bool:
    """The request comes from this pod itself, which is how `runai ... port-forward` arrives."""
    try:
        address = ipaddress.ip_address(host or '')
    except ValueError:
        return False
    return (getattr(address, 'ipv4_mapped', None) or address).is_loopback


# Whoever creates the first account is the admin. Through a port-forward that needs nothing more; from anywhere else it
# needs this code, which only the labeler's own log shows.
SETUP_CODE = secrets.token_hex(4)


class LoginThrottle:
    """Wait longer after each wrong password, per account name and address, so nobody can lock out others elsewhere."""
    FREE = 5          # wrong passwords before the first wait
    LONGEST = 300     # seconds
    FORGET = 3600     # seconds without an attempt
    KEPT = 10000

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._tries: dict[tuple[str, str], tuple[int, float]] = {}  # -> attempts without success, time of the last

    def attempt(self, username: str, host: str) -> int:
        """Counts an attempt, before its password is checked so that parallel ones count too. Returns the seconds to
        wait if it is too early; such an attempt is not counted."""
        key, now = (username, host), self._clock()
        with self._lock:
            tries, last = self._tries.get(key, (0, now))
            if now - last > self.FORGET:
                tries = 0
            wait = min(self.LONGEST, 2 ** min(tries - self.FREE, 20)) if tries >= self.FREE else 0
            left = last + wait - now
            if left > 0:
                return math.ceil(left)
            self._tries.pop(key, None)  # the dict stays ordered by last attempt
            self._tries[key] = (tries + 1, now)
            while len(self._tries) > self.KEPT:
                self._tries.pop(next(iter(self._tries)))
            return 0

    def success(self, username: str, host: str) -> None:
        with self._lock:
            self._tries.pop((username, host), None)
