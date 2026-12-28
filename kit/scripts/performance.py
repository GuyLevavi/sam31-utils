#!/usr/bin/env python3
"""performance.py - speed and memory of the web labeler, from the record it keeps.

  bash scripts/performance.sh                 # every propagation, and what was going on before each crash
  bash scripts/performance.sh --watch         # live, one line per measurement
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
options = parser.parse_args()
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
