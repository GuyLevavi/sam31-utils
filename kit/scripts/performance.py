#!/usr/bin/env python3
"""performance.py - speed and memory of the web labeler, from the record it keeps.

  bash scripts/performance.sh                 # every propagation, and what was going on before each crash
  bash scripts/performance.sh --watch         # live, one line per measurement
  bash scripts/performance.sh --check         # where the memory numbers come from, side by side; send this when they look wrong
  bash scripts/performance.sh path/to/performance.csv
"""
import argparse
import csv
import os
import time
from pathlib import Path

default = Path(os.environ.get('PROJECTS_DIR') or Path(os.environ.get('LABEL_UI_DATA') or Path.home() / 'label_ui_data') / 'vsl') / 'performance.csv'
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('file', nargs='?', type=Path, default=default)
parser.add_argument('--watch', action='store_true')
parser.add_argument('--check', action='store_true')
options = parser.parse_args()
if options.check:
    import subprocess
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'primary/vsl/backend'))
    from app.services import performance
    names = [name for name in sorted(os.environ) if name in ('CUDA_VISIBLE_DEVICES', 'LABEL_UI_GPU_LIMIT_GB', 'RUNAI_NUM_OF_GPUS')]
    print('Settings:', ', '.join(f'{name}={os.environ[name]}' for name in names) or 'none')
    for title, command in (('nvidia-smi', ['nvidia-smi']), ('programs on the GPU', ['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv'])):
        try:
            text = subprocess.run(command, capture_output=True, text=True, timeout=20)
            print(f'\n--- {title}\n{(text.stdout + text.stderr).strip()}')
        except (OSError, subprocess.SubprocessError) as exc:
            print(f'\n--- {title}: {exc}')
    print('\n--- RAM as the pod has it')
    for folder in ('/sys/fs/cgroup', '/sys/fs/cgroup/memory'):
        for name in ('memory.current', 'memory.max', 'memory.usage_in_bytes', 'memory.limit_in_bytes'):
            if (file := Path(folder, name)).is_file():
                print(f'{file}: {file.read_text().strip()}')
        if (file := Path(folder, 'memory.stat')).is_file():
            print(' '.join(line for line in file.read_text().splitlines() if line.split()[0].removeprefix('total_') in ('anon', 'rss', 'shmem', 'active_file', 'inactive_file', 'slab_reclaimable', 'hierarchical_memory_limit')))
    print('\n--- What the labeler makes of it (without what SAM itself reports)')
    for name, value in {**performance.gpu_memory(), **performance.ram()}.items():
        print(f'{name:14} {value:8.2f}')
    if options.file.exists():
        with options.file.open(newline='', encoding='utf-8', errors='replace') as file:
            last = list(csv.DictReader(file))[-1:]
        for row in last:
            print(f"\n--- What the running labeler wrote last, {row['time']}")
            for name in ('gpu_used_gb', 'gpu_total_gb', 'gpu_sam_gb', 'ram_used_gb', 'ram_limit_gb', 'ram_labeler_gb'):
                print(f"{name:14} {row.get(name) or '?':>8}")
    raise SystemExit(0)
if not options.file.exists():
    parser.exit(1, f'No record at {options.file}. Start the labeler once, or give the path of performance.csv.\n')

HEAD = f"{'time':19}  {'what':9}  {'clip':22} {'obj':>3} {'frames':>11} {'fps':>6} {'save%':>5} {'GPU GB':>12} {'GPU%':>4} {'RAM GB':>14} {'labeler':>7}"


def pair(row, a, b):
    return f"{row[a] or '?'}/{row[b] or '?'}"


def line(row):
    frames = pair(row, 'frames', 'frames_planned') if row['frames'] else ''
    return (f"{row['time'][:19]}  {row['event']:9}  {row['clip'][:22]:22} {row['objects']:>3} {frames:>11} {row['fps']:>6} {row['saving_pct']:>5}"
            f" {pair(row, 'gpu_used_gb', 'gpu_total_gb'):>12} {row['gpu_busy_pct']:>4} {pair(row, 'ram_used_gb', 'ram_limit_gb'):>14} {row['ram_labeler_gb']:>7}"
            f"  {row['note']}")


def rows(path):
    if not path.exists():
        return []
    with path.open(newline='', encoding='utf-8', errors='replace') as file:
        return [{k: v or '' for k, v in row.items() if k} for row in csv.DictReader(text.replace('\0', '') for text in file)]


if options.watch:
    print(HEAD)
    seen = max(0, len(rows(options.file)) - 5)
    try:
        while True:
            found = rows(options.file)
            seen = 0 if len(found) < seen else seen
            for row in found[seen:]:
                print(line(row), flush=True)
            seen = len(found)
            time.sleep(2)
    except KeyboardInterrupt:
        raise SystemExit(0)

found = rows(options.file.with_suffix('.old.csv')) + rows(options.file)
done = [row for row in found if row['event'] == 'done']
print(f'{len(done)} propagations. GPU and RAM are the highest values of each run.\n{HEAD}')
for row in done:
    print(line(row))
crashes = [i for i, row in enumerate(found) if i and row['event'] == 'start' and found[i - 1]['event'] != 'stop']
for i in crashes:
    print(f"\nThe labeler ended without a normal stop before {found[i]['time'][:19]}. Last measurements:\n{HEAD}")
    print('\n'.join(line(row) for row in found[max(0, i - 6):i]))
if not crashes:
    print('\nNo crash on record.')
