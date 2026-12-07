"""Master dataset checks (wraps validate.validate_master)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_master  # noqa: E402
import validate  # noqa: E402


class TestMaster(unittest.TestCase):
    def test_master_checks(self):
        for name, ok, detail in validate.validate_master(load_master()):
            with self.subTest(name):
                self.assertTrue(ok, detail)


if __name__ == "__main__":
    unittest.main()
