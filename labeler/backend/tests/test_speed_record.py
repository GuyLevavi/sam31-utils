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
        with self.smi('0, GPU-a, 100, 40960, [N/A], [N/A]\n1, GPU-b, 20480, 40960, [N/A], [N/A]\n'):
            self.assertEqual(performance.gpu_memory(), {'gpu_used_gb': 20.0, 'gpu_total_gb': 40.0})
            with patch.dict(performance.os.environ, CUDA_VISIBLE_DEVICES='GPU-a'):
                self.assertEqual(performance.gpu_memory()['gpu_used_gb'], 100 / 1024)

    @staticmethod
    def smi(rows, xml=''):
        return patch.object(performance.subprocess, 'run', side_effect=lambda command, **_: subprocess.CompletedProcess([], 0, xml if '-x' in command else rows))

    def test_a_slice_of_a_gpu_is_not_the_whole_one(self):
        xml = '<nvidia_smi_log><gpu><fb_memory_usage><total>81559 MiB</total><used>70000 MiB</used></fb_memory_usage><mig_devices><mig_device><fb_memory_usage>' \
              '<total>40960 MiB</total><used>10240 MiB</used></fb_memory_usage></mig_device></mig_devices></gpu></nvidia_smi_log>'
        with self.smi('0, GPU-a, 70000, 81559, [N/A], Enabled\n', xml):
            self.assertEqual(performance.gpu_memory(), {'gpu_used_gb': 10.0, 'gpu_total_gb': 40.0})

    def test_two_sources_for_the_gpu(self):
        own = lambda used, total: patch.object(performance, 'torch_memory', return_value={'gpu_used_gb': used, 'gpu_total_gb': total, 'gpu_sam_gb': 12.0, 'gpu_spare_gb': 1.0})
        seen = lambda smi: tuple(performance.gpu_memory(smi)[name] for name in ('gpu_used_gb', 'gpu_total_gb'))
        with own(20.0, 40.0):
            self.assertEqual(seen({'gpu_used_gb': 22.0, 'gpu_total_gb': 40.0}), (22.0, 40.0))  # the same GPU: the higher use
            self.assertEqual(seen({'gpu_used_gb': 60.0, 'gpu_total_gb': 80.0}), (20.0, 40.0))  # nvidia-smi tells about all of it
            self.assertEqual(seen({}), (20.0, 40.0))
        with own(60.0, 80.0):
            self.assertEqual(seen({'gpu_used_gb': 15.0, 'gpu_total_gb': 40.0}), (15.0, 40.0))
            with patch.object(performance, 'GPU_LIMIT', 40.0):
                self.assertEqual(seen({'gpu_used_gb': 60.0, 'gpu_total_gb': 80.0}), (12.6, 40.0))

    def cgroup(self, folder, files):
        folder = self.path.parent / folder
        folder.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (folder / name).write_text(text)

    def test_ram_is_that_of_the_pod(self):
        gb, root, own = 2 ** 30, self.path.parent, self.path.parent / 'own'
        stat = f'anon {gb}\nactive_file {gb}\ninactive_file {2 * gb}\nslab_reclaimable {gb}\n'
        self.cgroup('v2', {'memory.stat': stat, 'memory.current': f'{10 * gb}\n', 'memory.max': f'{64 * gb}\n'})
        self.assertEqual(performance._cgroup(root / 'v2', own), (6.0, 64.0, 2.0))
        self.cgroup('v2', {'memory.max': 'max\n'})
        self.assertEqual(performance._cgroup(root / 'v2', own), (6.0, None, 2.0))
        stat = f'active_file 0\ntotal_active_file {gb}\ntotal_inactive_file {gb}\n'
        self.cgroup('v1/memory', {'memory.stat': stat, 'memory.usage_in_bytes': str(5 * gb), 'memory.limit_in_bytes': str(32 * gb)})
        self.assertEqual(performance._cgroup(root / 'v1', own), (3.0, 32.0, 1.0))
        self.cgroup('v1/memory', {'memory.limit_in_bytes': '9223372036854771712'})
        self.assertEqual(performance._cgroup(root / 'v1', own), (3.0, None, 1.0))
        self.assertIsNone(performance._cgroup(root / 'none', own))

    def memory(self, used, **gpu):
        return patch.multiple(performance, ram=lambda: {'ram_used_gb': used, 'ram_limit_gb': 100.0}, gpu_memory=lambda smi=None: gpu)

    def test_high_memory_warns_and_nearly_full_stops(self):
        monitor, reports, stopped = PerformanceMonitor(self.path), [], []
        run = monitor.begin('a.mp4', 3, 10, reports.append, lambda: stopped.append(1))
        with self.memory(80):
            monitor._measure('idle')
            self.assertEqual((monitor.warning, stopped), ('', []))
        with self.memory(86):
            monitor._measure('idle')
            self.assertEqual((reports[-1]['warning'], stopped), ('RAM is high: 86.0 of 100 GB.', []))
            monitor.refuse()
        with self.memory(93):
            monitor._check()
            monitor._check()
            self.assertEqual((run.halted, stopped), ('RAM is nearly full: 93.0 of 100 GB.', [1]))
            self.assertRaises(RuntimeError, monitor.refuse)
        monitor.end(run, 'cancelled')
        self.assertIn('stopping', [r['event'] for r in self.rows()])
        with self.memory(50):
            monitor._measure('idle')
            self.assertEqual(monitor.warning, '')

    def test_gpu_memory_torch_can_reuse_is_not_full(self):
        self.assertEqual(performance._pressure({'gpu_used_gb': 39.5, 'gpu_total_gb': 40.0, 'gpu_spare_gb': 10.0})[0], 0)
        self.assertEqual(performance._pressure({'gpu_used_gb': 39.5, 'gpu_total_gb': 40.0, 'gpu_spare_gb': 0.1})[0], 2)
        self.assertEqual(performance._pressure({'ram_used_gb': 500.0})[0], 0)  # no limit known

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
