"""label_ui_kit: how fast propagation runs and how much memory the GPU and the pod use.

One thread measures every 5 s while something is tracked and once a minute otherwise. Each measurement is a line in
performance.csv in the labels folder, on disk before the next one starts, so the last lines before a crash are there.
scripts/performance.py sums the file up. Standard library only; it must never disturb the labeler."""
import csv
import ctypes
import gc
import logging
import os
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree
from typing import Any, Callable

logger = logging.getLogger(__name__)

RUN_SECONDS, IDLE_SECONDS, PRINT_SECONDS = 5, 60, 30
CHECK_SECONDS = 1  # RAM during a run: when it runs out the pod is killed without notice
RAM_STOP, GPU_STOP = (float(os.getenv(name) or default) for name, default in (('LABEL_UI_RAM_STOP', 92), ('LABEL_UI_GPU_STOP', 97)))  # percent; 0: never
WARN_BEFORE = 7  # percent below that
MAX_BYTES = 5_000_000  # then the file starts over; the one before is kept as performance.old.csv
GPU_LIMIT = float(os.getenv('LABEL_UI_GPU_LIMIT_GB') or 0)  # your share of a GPU, where nothing in the pod tells it
GB = 2 ** 30
MEMORY = ('gpu_used_gb', 'gpu_total_gb', 'gpu_sam_gb', 'gpu_busy_pct', 'ram_used_gb', 'ram_limit_gb', 'ram_labeler_gb')
FIELDS = ('time', 'event', 'clip', 'objects', 'frames', 'frames_planned', 'seconds', 'fps', 'fps_now', 'saving_pct', *MEMORY, 'note')


def _smi(*arguments: str) -> str:
    return subprocess.run(['nvidia-smi', *arguments], capture_output=True, text=True, timeout=5, check=True).stdout


def smi_memory() -> dict[str, float]:
    """The GPU that SAM gets, as nvidia-smi has it. {} if it does not tell."""
    try:
        rows = [[value.strip() for value in line.split(',')] for line in _smi('--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu,mig.mode.current', '--format=csv,noheader,nounits').splitlines()]
        rows = [row for row in rows if len(row) == 6]
        mine = (os.getenv('CUDA_VISIBLE_DEVICES') or '').split(',')[0].strip()
        row = next((row for row in rows if mine and (row[0] == mine or row[1].startswith(mine))), max(rows, key=lambda row: _number(row[2]) or 0, default=None))
        if any(row[5] == 'Enabled' for row in rows):  # a slice of a GPU (MIG): the numbers above are those of the whole one
            parts = [part for gpu in ElementTree.fromstring(_smi('-q', '-x')).iter('gpu') for part in gpu.iter('mig_device')]
            sizes = [(_mib(part, 'used'), _mib(part, 'total')) for part in parts]
            sizes = [size for size in sizes if size[0] is not None and size[1]]
            return {'gpu_used_gb': sizes[0][0] / 1024, 'gpu_total_gb': sizes[0][1] / 1024} if sizes else {}
        used, total, busy = (_number(value) for value in row[2:5]) if row else (None, None, None)
        return {} if used is None or not total else {'gpu_used_gb': used / 1024, 'gpu_total_gb': total / 1024, **({} if busy is None else {'gpu_busy_pct': busy})}
    except (OSError, ValueError, ElementTree.ParseError, subprocess.SubprocessError):
        return {}


def _mib(part, name: str) -> float | None:
    return _number((part.findtext(f'fb_memory_usage/{name}') or '').split(' ')[0])


def torch_memory() -> dict[str, float]:
    """The same GPU as its driver tells SAM, and SAM's own share. {} until SAM is loaded in this process."""
    torch = sys.modules.get('torch')
    try:
        if torch is None or not torch.cuda.is_initialized():
            return {}
        device = max(range(torch.cuda.device_count()), key=torch.cuda.memory_reserved)
        reserved = torch.cuda.memory_reserved(device)
        free, total = torch.cuda.mem_get_info(device)
        return {'gpu_used_gb': (total - free) / GB, 'gpu_total_gb': total / GB, 'gpu_sam_gb': reserved / GB,
                'gpu_spare_gb': (reserved - torch.cuda.memory_allocated(device)) / GB}  # held by torch, free for SAM
    except Exception:
        logger.debug('no GPU numbers from torch', exc_info=True)
        return {}


def gpu_memory(smi: dict[str, float] | None = None) -> dict[str, float]:
    """Of the two sources the one with the smaller total counts: with part of a GPU, one of them may tell about all of it.
    When they mean the same GPU the higher use counts, because either may leave something out."""
    smi, own = smi_memory() if smi is None else smi, torch_memory()
    found = {**smi, **own}
    if smi and own:
        small, large = sorted((smi, own), key=lambda source: source['gpu_total_gb'])
        same = large['gpu_total_gb'] < small['gpu_total_gb'] * 1.1
        found['gpu_total_gb'] = small['gpu_total_gb']
        found['gpu_used_gb'] = max(smi['gpu_used_gb'], own['gpu_used_gb']) if same else small['gpu_used_gb']
    if GPU_LIMIT and found and found['gpu_total_gb'] > GPU_LIMIT * 1.1:  # neither knows about the share: count SAM only
        found['gpu_total_gb'] = GPU_LIMIT
        found['gpu_used_gb'] = min(found['gpu_used_gb'], found.get('gpu_sam_gb', 0) + 0.6)  # what CUDA itself takes
    return found


def _cgroup(root: Path = Path('/sys/fs/cgroup'), own: Path = Path('/proc/self/cgroup')) -> tuple[float, float | None, float] | None:
    """RAM of the pod, its limit, and the files it caches that Kubernetes and Run:ai count as used too, in GB. The numbers
    of the machine say nothing about when the pod is killed."""
    folders = [(root, 'memory.current', 'memory.max', ''), (root / 'memory', 'memory.usage_in_bytes', 'memory.limit_in_bytes', 'total_')]
    try:
        inside = next(line.split('::', 1)[1].strip('/ \n') for line in own.read_text().splitlines() if '::' in line)
        folders.append((root / inside, 'memory.current', 'memory.max', ''))
    except (OSError, StopIteration):
        pass
    for folder, current, limit, prefix in folders:
        try:
            values = {name: int(value) for name, value in (line.split() for line in (folder / 'memory.stat').read_text().splitlines())}
            used = int((folder / current).read_text())
            text = (folder / limit).read_text().strip()
        except (OSError, ValueError):
            continue
        for name in ('active_file', 'inactive_file', 'slab_reclaimable'):  # given back before the pod runs out
            used -= values.get(prefix + name, 0)
        limits = [int(value) for value in (text, str(values.get('hierarchical_memory_limit', ''))) if value.isdigit() and int(value) < 1 << 50]
        files = values.get(prefix + 'active_file', 0) + values.get(prefix + 'slab_reclaimable', 0)
        return max(0, used) / GB, min(limits) / GB if limits else None, files / GB
    return None


def ram() -> dict[str, float]:
    """RAM of the pod that it cannot give back, and its limit. Without a cgroup, those of the machine."""
    found = _cgroup()
    if found:
        return {'ram_used_gb': found[0], 'ram_files_gb': found[2], **({'ram_limit_gb': found[1]} if found[1] else {})}
    try:
        machine = {line.split(':')[0]: int(line.split()[1]) / 2 ** 20 for line in Path('/proc/meminfo').read_text().splitlines()}
        return {'ram_used_gb': machine['MemTotal'] - machine['MemAvailable'], 'ram_limit_gb': machine['MemTotal']}
    except (OSError, ValueError, KeyError, IndexError):
        return {}


def give_back_ram() -> None:
    """Python and the C library keep freed memory; hand it back to the pod."""
    gc.collect()
    try:
        ctypes.CDLL(None).malloc_trim(0)
    except (OSError, AttributeError):
        pass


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


ADVICE = 'Close other programs in the pod, or restart the labeler; the labels are saved.'


def _pressure(memory: dict[str, float]) -> tuple[int, str]:
    """0 fine, 1 high, 2 nearly full, and what to tell the user."""
    worst = (0, '')
    for name, stop, used, total, spare in (('RAM', RAM_STOP, 'ram_used_gb', 'ram_limit_gb', 0), ('GPU memory', GPU_STOP, 'gpu_used_gb', 'gpu_total_gb', memory.get('gpu_spare_gb', 0))):
        if not stop or not memory.get(total) or used not in memory:
            continue
        percent = 100 * (memory[used] - spare) / memory[total]
        level = 2 if percent >= stop else 1 if percent >= stop - WARN_BEFORE else 0
        if level > worst[0]:
            worst = level, f"{name} is {'nearly full' if level == 2 else 'high'}: {memory[used]:.1f} of {memory[total]:.0f} GB."
    return worst


class Run:
    """One propagation being measured."""

    def __init__(self, clip: str, objects: int, planned: int, report: Callable[[dict], None], stop: Callable[[], None]):
        self.clip, self.objects, self.planned, self.report, self.stop = clip, objects, planned, report, stop
        self.halted = ''  # why it was stopped, if memory ran out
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
        self._printed = self._trimmed = 0.0
        self._asking, self._asked, self._answer = threading.Lock(), float('-inf'), {}
        self._smi: dict[str, float] = {}  # the last answer of nvidia-smi
        self.warning = ''  # shown in the page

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

    def begin(self, clip: str, objects: int, planned: int, report: Callable[[dict], None], stop: Callable[[], None] = lambda: None) -> Run:
        run = Run(clip, objects, planned, report, stop)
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
            run.seen(self._memory())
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
            due = time.monotonic() + (RUN_SECONDS if busy else IDLE_SECONDS)
            while busy and not self._wake.wait(CHECK_SECONDS) and time.monotonic() < due:
                self._check()
            if not busy:
                self._wake.wait(IDLE_SECONDS)
            self._wake.clear()
            if not self._stopping:
                self._measure('idle')

    def _memory(self) -> dict[str, float]:
        self._smi = smi_memory()
        return {**gpu_memory(self._smi), **ram(), 'ram_labeler_gb': _own_ram()}

    def now(self) -> dict[str, float]:
        """Memory in use; measured again after 3 s."""
        with self._asking:
            if time.monotonic() - self._asked > 3:
                self._answer, self._asked = self._memory(), time.monotonic()
            return dict(self._answer)

    def refuse(self) -> None:
        """Do not begin a run that would have to stop at once."""
        level, text = _pressure(ram())
        if level == 2:
            raise RuntimeError(f'{text} Propagate would be stopped at once. {ADVICE}')

    def _check(self) -> None:
        """Between two measurements: what takes no time to read. nvidia-smi is asked every few seconds only."""
        try:
            memory = {**gpu_memory(self._smi), **ram()}
            with self._lock:
                runs = list(self._runs)
            for run in runs:
                run.seen(memory)  # or the highest value would be missed
                run.report({**run.speed(), **memory, 'warning': self.warning})
            if _pressure(memory)[0] == 2:
                self._guard({**memory, 'ram_labeler_gb': _own_ram()}, runs)
        except Exception:
            logger.warning('memory not checked', exc_info=True)

    def _guard(self, memory: dict[str, float], runs: list[Run]) -> None:
        """Warn when memory gets high. Stop the runs before it is gone: what they have done is saved, a killed pod takes the rest along."""
        level, text = _pressure(memory)
        if level and 'RAM' in text and time.monotonic() - self._trimmed > 30:
            self._trimmed = time.monotonic()
            give_back_ram()
            memory.update(ram())
            level, text = _pressure(memory)
        if level and not self.warning:
            print(f'[performance] {text}', flush=True)
        self.warning = text
        for run in runs if level == 2 else []:
            if not run.halted:
                run.halted = text
                run.stop()
                self._write({'event': 'stopping', 'note': text, **run.speed(), **memory})
                print(f'[performance] propagation stopped: {text}', flush=True)

    def _measure(self, event: str) -> None:
        try:
            memory = self._memory()
            with self._lock:
                runs = list(self._runs)
            if not runs or event == 'start':
                self._write({'event': event, **memory})
            self._guard(memory, runs)
            for run in runs:
                run.seen(memory)
                row = {**run.speed(), **memory}
                self._write({'event': 'running', 'note': self.warning, **row})
                run.report({**row, 'warning': self.warning})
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
