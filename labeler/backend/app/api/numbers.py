"""label_ui_kit: object numbers may only change while nothing is working with them."""
import threading
from collections import Counter
from contextlib import contextmanager
from functools import wraps

_lock = threading.Lock()
_users: Counter = Counter()  # project -> requests that hold on to object numbers


class NumbersInUse(RuntimeError):
    pass


def keeps_numbers(endpoint):
    """For endpoints that look an object number up and write under it later."""
    @wraps(endpoint)
    def wrapped(project_id, *args, **kwargs):
        with _lock:
            _users[project_id] += 1
        try:
            return endpoint(project_id, *args, **kwargs)
        finally:
            with _lock:
                _users[project_id] -= 1
    return wrapped


@contextmanager
def changing_numbers(project_id: str):
    with _lock:
        if _users[project_id] > 0:
            raise NumbersInUse('Something is still being saved in this project. Try again in a moment.')
        yield
