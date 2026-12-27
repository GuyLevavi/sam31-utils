"""label_ui_kit: how fast propagation runs and how much memory the GPU and the pod use.

One thread measures every 5 s while something is tracked and once a minute otherwise. Each measurement is a line in
performance.csv in the labels folder, on disk before the next one starts, so the last lines before a crash are there.
scripts/performance.py sums the file up. Standard library only; it must never disturb the labeler."""
import csv
import logging
import os
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

RUN_SECONDS, IDLE_SECONDS, PRINT_SECONDS = 5, 60, 30
MAX_BYTES = 5_000_000  # then the file starts over; the one before is kept as performance.old.csv
GB = 2 ** 30
MEMORY = ('gpu_used_gb', 'gpu_total_gb', 'gpu_sam_gb', 'gpu_busy_pct', 'ram_used_gb', 'ram_limit_gb', 'ram_labeler_gb')
FIELDS = ('time', 'event', 'clip', 'objects', 'frames', 'frames_planned', 'seconds', 'fps', 'fps_now', 'saving_pct', *MEMORY, 'note')


def gpu_memory() -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        text = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'],
                              capture_output=True, text=True, timeout=5, check=True).stdout
        rows = [[_number(value) for value in line.split(',')] for line in text.splitlines()]
        used, total, busy = max((row for row in rows if len(row) == 3 and row[0] is not None and row[1]), key=lambda row: row[0])
        out = {'gpu_used_gb': used / 1024, 'gpu_total_gb': total / 1024}
        if busy is not None:
            out['gpu_busy_pct'] = busy
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    torch = sys.modules.get('torch')  # without a GPU pool SAM runs in this process
    try:
        if torch is not None and torch.cuda.is_initialized():
            out['gpu_sam_gb'] = torch.cuda.memory_reserved() / GB
            if 'gpu_used_gb' not in out:
                free, total = torch.cuda.mem_get_info()
                out.update(gpu_used_gb=(total - free) / GB, gpu_total_gb=total / GB)
    except Exception:
        logger.debug('no GPU numbers from torch', exc_info=True)
    return out


def ram() -> dict[str, float]:
    """RAM that cannot be given back: file cache is left out, because it makes way by itself."""
    out: dict[str, float] = {}
    for stat, limit, names in (('/sys/fs/cgroup/memory.stat', '/sys/fs/cgroup/memory.max', ('anon', 'shmem')),
                               ('/sys/fs/cgroup/memory/memory.stat', '/sys/fs/cgroup/memory/memory.limit_in_bytes', ('total_rss', 'total_shmem'))):
        try:
            values = dict(line.split() for line in Path(stat).read_text().splitlines())
            out['ram_used_gb'] = sum(int(values.get(name, 0)) for name in names) / GB
        except (OSError, ValueError):
            continue
        try:
            out['ram_limit_gb'] = int(Path(limit).read_text()) / GB
        except (OSError, ValueError):  # "max": no limit
            pass
        break
    try:
        machine = {line.split(':')[0]: int(line.split()[1]) / 2 ** 20 for line in Path('/proc/meminfo').read_text().splitlines()}
        out.setdefault('ram_used_gb', machine['MemTotal'] - machine['MemAvailable'])
        out['ram_limit_gb'] = min(out.get('ram_limit_gb', machine['MemTotal']), machine['MemTotal'])
    except (OSError, ValueError, KeyError, IndexError):
        pass
    out['ram_labeler_gb'] = _own_ram()
    return out


def _own_ram() -> float:
    """This process and everything it started."""
    parents, sizes = {}, {}
    for entry in Path('/proc').glob('[0-9]*/status'):
        try:
            values = dict(line.split(':', 1) for line in entry.read_text().splitlines() if ':' in line)
            pid = int(values['Pid'])
            parents[pid] = int(values['PPid'])
            sizes[pid] = sum(int(values.get(name, '0').split()[0]) for name in ('RssAnon', 'RssShmem')) / 2 ** 20
        except (OSError, ValueError, KeyError):
            continue
    ours = {os.getpid()}
    while more := {pid for pid, parent in parents.items() if parent in ours} - ours:
        ours |= more
    return sum(sizes.get(pid, 0) for pid in ours)


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:  # "[N/A]", on part of a GPU
        return None


class Run:
    """One propagation being measured."""

    def __init__(self, clip: str, objects: int, planned: int, report: Callable[[dict], None]):
        self.clip, self.objects, self.planned, self.report = clip, objects, planned, report
        self.began = time.monotonic()
        self.times: deque[float] = deque([self.began], maxlen=100)
        self.frames, self.saving, self.peak = 0, 0.0, {}

    def frame(self, saving: float) -> None:
        self.frames += 1
        self.saving += saving
        self.times.append(time.monotonic())

    def speed(self) -> dict[str, Any]:
        now, times = time.monotonic(), list(self.times)
        recent = [t for t in times if now - t <= 10]
        since = recent[0] if len(recent) == len(times) or len(recent) > 1 else now - 10
        seconds = max(now - self.began, 1e-3)
        return {'clip': self.clip, 'objects': self.objects, 'frames': self.frames, 'frames_planned': self.planned, 'seconds': seconds,
                'fps': self.frames / seconds, 'fps_now': (len(recent) - 1) / max(now - since, 1e-3) if len(recent) > 1 else 0.0,
                'saving_pct': 100 * self.saving / seconds}

    def seen(self, memory: dict[str, float]) -> None:
        for name, value in memory.items():
            self.peak[name] = max(value, self.peak.get(name, value))


class PerformanceMonitor:
    def __init__(self, path: Path):
        self.path = path
        self._runs: list[Run] = []
        self._lock = threading.Lock()
        self._writing = threading.Lock()
        self._wake = threading.Event()
        self._stopping = False
        self._thread: threading.Thread | None = None
        self._printed = 0.0

    def start(self) -> None:
        if self._thread:
            return
        self._thread = threading.Thread(target=self._loop, name='performance', daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stopping = True
        self._wake.set()
        if self._thread:
            self._thread.join(6)
            self._write({'event': 'stop'})

    def begin(self, clip: str, objects: int, planned: int, report: Callable[[dict], None]) -> Run:
        run = Run(clip, objects, planned, report)
        with self._lock:
            self._runs.append(run)
        self._wake.set()
        return run

    def end(self, run: Run, note: str) -> dict[str, Any]:
        """Take a last measurement; the memory numbers are the highest of the run."""
        with self._lock:
            if run in self._runs:
                self._runs.remove(run)
        try:
            speed = run.speed()
            run.seen({**gpu_memory(), **ram()})
            row = {**speed, **run.peak}
            self._write({'event': 'done', 'note': note, **row})
            self._print('propagation ended', row)
            return row
        except Exception:
            logger.warning('performance not recorded', exc_info=True)
            return {}

    def _loop(self) -> None:
        self._measure('start')
        while not self._stopping:
            with self._lock:
                busy = bool(self._runs)
            self._wake.wait(RUN_SECONDS if busy else IDLE_SECONDS)
            self._wake.clear()
            if not self._stopping:
                self._measure('idle')

    def _measure(self, event: str) -> None:
        try:
            memory = {**gpu_memory(), **ram()}
            with self._lock:
                runs = list(self._runs)
            if not runs or event == 'start':
                self._write({'event': event, **memory})
            for run in runs:
                run.seen(memory)
                row = {**run.speed(), **memory}
                self._write({'event': 'running', **row})
                run.report(row)
                if time.monotonic() - self._printed >= PRINT_SECONDS:
                    self._printed = time.monotonic()
                    self._print('propagation', row)
        except Exception:
            logger.warning('performance not recorded', exc_info=True)

    @staticmethod
    def _print(what: str, row: dict) -> None:
        value = lambda name: f'{row[name]:.1f}' if name in row else '?'
        print(f"[performance] {what}: {row['frames']}/{row['frames_planned']} frames, {row['objects']} objects, {row['fps']:.1f} fps"
              f" | GPU {value('gpu_used_gb')} of {value('gpu_total_gb')} GB | RAM {value('ram_used_gb')} of {value('ram_limit_gb')} GB"
              f" (labeler {value('ram_labeler_gb')})", flush=True)

    def _write(self, row: dict) -> None:
        with self._writing:
            try:
                if self.path.exists() and self.path.stat().st_size > MAX_BYTES:
                    self.path.replace(self.path.with_suffix('.old.csv'))
                fresh = not self.path.exists()
                with self.path.open('a', newline='', encoding='utf-8') as file:
                    writer = csv.DictWriter(file, FIELDS, extrasaction='ignore')
                    if fresh:
                        writer.writeheader()
                    writer.writerow({'time': datetime.now().astimezone().isoformat(timespec='seconds'),
                                     **{k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()}})
                    file.flush()
                    os.fsync(file.fileno())
            except OSError:
                logger.warning('cannot write %s', self.path, exc_info=True)
