"""label_ui_kit v12: the record of speed and memory."""
import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.services import performance
from app.services.performance import PerformanceMonitor

SCRIPT = Path(__file__).resolve().parents[3] / 'kit/scripts/performance.py'


class PerformanceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'performance.csv'

    def rows(self):
        with self.path.open() as file:
            return list(csv.DictReader(file))

    def test_a_run_is_recorded_while_it_lasts(self):
        monitor, reports = PerformanceMonitor(self.path), []
        run = monitor.begin('a.mp4', 3, 10, reports.append)
        run.frame(.0)
        with patch.object(performance, 'gpu_memory', side_effect=[{'gpu_used_gb': 9.0}, {'gpu_used_gb': 4.0}]):
            monitor._measure('idle')
            self.assertEqual([r['event'] for r in self.rows()], ['running'])
            self.assertEqual((reports[0]['frames'], reports[0]['gpu_used_gb']), (1, 9.0))
            self.assertEqual(monitor.end(run, 'done')['gpu_used_gb'], 9.0)  # the highest
        monitor._measure('idle')
        self.assertEqual([r['event'] for r in self.rows()], ['running', 'done', 'idle'])
        self.assertGreater(float(self.rows()[0]['ram_labeler_gb']), 0)

    def test_nothing_stops_when_it_cannot_write(self):
        monitor = PerformanceMonitor(Path('/proc/nowhere/performance.csv'))
        with self.assertLogs('app.services.performance'):
            self.assertIn('fps', monitor.end(monitor.begin('a', 1, 1, lambda row: None), 'done'))

    def test_part_of_a_gpu_reports_no_load(self):
        with patch.object(performance.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, '100, 40960, [N/A]\n20480, 40960, [N/A]\n')):
            self.assertEqual(performance.gpu_memory(), {'gpu_used_gb': 20.0, 'gpu_total_gb': 40.0})

    def test_the_summary_shows_runs_and_crashes(self):
        monitor = PerformanceMonitor(self.path)
        for event in ('start', 'idle'):
            monitor._measure(event)
        monitor.end(monitor.begin('a.mp4', 3, 10, lambda row: None), 'done')
        monitor._measure('start')
        monitor._write({'event': 'stop'})
        monitor._measure('start')
        text = subprocess.run([sys.executable, SCRIPT, self.path], capture_output=True, text=True, check=True).stdout
        self.assertIn('1 propagations', text)
        self.assertEqual(text.count('without a normal stop'), 1)
