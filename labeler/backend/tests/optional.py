"""Skip markers for tests that need more than the web stack.

SAM3_SRC names a facebookresearch/sam3 checkout (default: labeler/sam3). When it is set, as in CI, nothing is
skipped: a missing torch or a wrong path fails the tests instead of hiding them.
"""
import os
from importlib.util import find_spec
from pathlib import Path
import unittest

SAM3_SRC = Path(os.environ.get('SAM3_SRC') or Path(__file__).resolve().parents[2] / 'sam3')
REQUIRED = bool(os.environ.get('SAM3_SRC'))
HAS_TORCH = find_spec('torch') is not None

needs_torch = unittest.skipUnless(REQUIRED or HAS_TORCH, 'needs torch (the CPU build is enough)')
needs_sam3 = unittest.skipUnless(REQUIRED or (HAS_TORCH and (SAM3_SRC / 'sam3/model').is_dir()),
                                 'needs torch and the SAM 3 source: set SAM3_SRC to a facebookresearch/sam3 checkout')
