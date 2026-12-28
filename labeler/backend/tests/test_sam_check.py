"""The labeler starts only with the sam3 it was written for, and never labels with a stand-in model."""
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from app.config import Settings
from app.services import sam_check
from app.services.sam_check import Sam3VersionError, check_sam3
from app.services.sam_service import SAMService


class Sam3CheckTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.repo = Path(temp.name)
        self.package = self.repo / 'sam3'
        for name in sam_check.TESTED_FILES:
            path = self.package / name
            path.parent.mkdir(parents=True, exist_ok=True)
            lines = []
            for owner, names in sam_check.NEEDED.get(name, {}).items():
                lines += [f'class {owner}:'] if owner else []
                lines += [('    ' if owner else '') + f'def {wanted}(): pass' for wanted in names]
            path.write_text('\n'.join(lines) + '\n')
        (self.package / '__init__.py').write_text('')
        tested = patch.dict(sam_check.TESTED_FILES, sam_check.fingerprints(self.package))
        tested.start()
        self.addCleanup(tested.stop)
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop('SAM3_ALLOW_UNTESTED', None)

    def edit(self, name, old, new):
        path = self.package / name
        path.write_text(path.read_text().replace(old, new))

    def test_the_tested_version_passes_with_either_line_ending(self):
        self.assertIn(sam_check.TESTED_COMMIT, check_sam3(self.repo))
        path = self.package / 'model_builder.py'
        path.write_bytes(path.read_bytes().replace(b'\n', b'\r\n'))
        self.assertIn('tested with', check_sam3(self.repo))

    def test_another_version_is_refused_unless_allowed(self):
        self.edit('model/multiplex_utils.py', 'pass', 'return 1')
        with self.assertRaisesRegex(Sam3VersionError, r'model/multiplex_utils\.py.*SAM3_ALLOW_UNTESTED=1'):
            check_sam3(self.repo)
        os.environ['SAM3_ALLOW_UNTESTED'] = '1'
        self.assertTrue(check_sam3(self.repo).startswith('WARNING'))

    def test_a_version_without_what_we_call_is_always_refused(self):
        os.environ['SAM3_ALLOW_UNTESTED'] = '1'
        self.edit('model/video_tracking_multiplex.py', '_forward_sam_heads', '_forward_heads')
        with self.assertRaisesRegex(Sam3VersionError, r'lacks.*VideoTrackingMultiplex\._forward_sam_heads'):
            check_sam3(self.repo)

    def test_a_missing_sam3_says_so(self):
        with patch('importlib.util.find_spec', return_value=None), self.assertRaisesRegex(Sam3VersionError, 'not installed'):
            check_sam3(self.repo / 'nowhere')

    def service(self, build):
        builder = ModuleType('sam3.model_builder')
        builder.build_sam3_predictor = build
        for patcher in (patch.dict(sys.modules, {'sam3': ModuleType('sam3'), 'sam3.model_builder': builder}), patch.object(sys, 'path', list(sys.path)),
                        patch.object(SAMService, '_activate_torch_device'), patch.object(SAMService, '_torch_device_context')):
            patcher.start()
            self.addCleanup(patcher.stop)
        root = self.repo
        return SAMService(Settings(root, root, root, root / 'sam3.pt', root / 'sam3.1.pt', 'sam3_multiplex_video', 'bfloat16', 'cuda:0'), SimpleNamespace())

    def test_a_model_that_does_not_load_is_an_error_and_not_a_mock(self):
        built = []

        def build(**kwargs):
            built.append(kwargs['version'])
            raise OSError('no such checkpoint')
        service = self.service(build)
        for _ in range(2):  # trying again tries SAM again
            with patch.object(SAMService, '_inference_context'), self.assertRaisesRegex(RuntimeError, 'no such checkpoint'):
                service.start_video_session('p', '', 'frames')
            self.assertEqual(service.backend_name(), 'sam3_multiplex_video')
            self.assertEqual(service._sessions, {})
            self.assertIn('no such checkpoint', service.fallback_error())
        self.assertEqual(built, ['sam3.1', 'sam3.1'])  # nor SAM 3 in its place

    def test_the_model_is_not_built_from_another_version(self):
        self.edit('model/io_utils.py', '\n', '# changed\n')
        service = self.service(lambda **_: self.fail('built'))
        with self.assertRaisesRegex(RuntimeError, 'not the one the labeler was tested with'):
            service.load_model()

    def test_loading_again_after_release_is_checked_too(self):
        service = self.service(lambda **_: SimpleNamespace(model=SimpleNamespace(), _all_inference_states={}))
        with patch.object(SAMService, '_configure_interactive_video_tracking'):
            service.load_model()
        self.assertTrue(service.loaded()[0])
        service.unload()
        self.assertEqual(service.loaded(), (False, []))
        self.edit('model/io_utils.py', '\n', '# changed\n')
        with self.assertRaisesRegex(RuntimeError, 'not the one the labeler was tested with'):
            service.start_video_session('p', '', 'frames')
        self.assertEqual((service.loaded(), service.backend_name()), ((False, []), 'sam3_multiplex_video'))

    def test_the_server_stops_at_startup(self):
        from app import main
        self.edit('model/io_utils.py', '\n', '# changed\n')
        for backend, stops in (('sam3_multiplex_video', True), ('mock', False)):
            with patch.object(main, 'sam_service', SimpleNamespace(backend_name=lambda: backend)), \
                    patch.object(main, 'settings', SimpleNamespace(sam_repo_path=self.repo)), redirect_stdout(io.StringIO()) as printed:
                if stops:
                    self.assertRaises(Sam3VersionError, main.check_model_code)
                    self.assertIn('does not start', printed.getvalue())
                else:
                    main.check_model_code()
                    self.assertIn('mock mode', printed.getvalue())


if __name__ == '__main__':
    unittest.main()
