"""Output isolation checks that require no data download or fitting."""

from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from oscillations.__main__ import output_directory


class OutputDirectory(TestCase):
    def test_defaults_preserve_bundled_and_previous_results(self):
        with TemporaryDirectory() as root, chdir(root):
            reference = Path("results")
            reference.mkdir()
            (reference / "sentinel").write_text("original")
            first = output_directory(None)
            (first / "sentinel").write_text("earlier run")
            second = output_directory(None)
            self.assertTrue(first.is_dir() and second.is_dir())
            self.assertEqual(first.parent.resolve(), Path(".cache").resolve())
            self.assertEqual(second.parent.resolve(), Path(".cache").resolve())
            self.assertNotEqual(first, second)
            self.assertEqual((first / "sentinel").read_text(), "earlier run")
            self.assertEqual((reference / "sentinel").read_text(), "original")

    def test_explicit_destination_is_honoured(self):
        with TemporaryDirectory() as root:
            destination = Path(root) / "custom" / "results"
            self.assertEqual(output_directory(destination), destination)
            self.assertTrue(destination.is_dir())
            self.assertEqual(output_directory(destination), destination)
