# test_calibrate.py --- Tests of calibrate.py.
# Copyright (C) 2026 Michael A Jones.  GPL-3.0-or-later; see LICENSE.

"""Tests of calibrate.py: reading LFW's files safely and fitting the curve.

Run in the build container by ./build-appimage.sh --test. Every file a test
reads it makes itself, in a temporary folder.
"""

import io
import os
import tarfile
import tempfile
import unittest
from unittest import mock

import numpy as np

import calibrate


class TestFiles(unittest.TestCase):
    """LFW's archive and pairs.txt."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def write(self, name, text):
        """A file NAME in the test's own folder holding TEXT; its path."""
        path = os.path.join(self.folder.name, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def test_pinned_file_accepted(self):
        path = self.write("pairs.txt", "1 1\n")
        with mock.patch.dict(calibrate.PINNED, {"pairs.txt": calibrate.sha256(path)}):
            calibrate.check_pinned(path, "pairs.txt")

    def test_other_file_refused(self):
        path = self.write("pairs.txt", "1 1\n")
        with self.assertRaises(SystemExit) as stop:
            calibrate.check_pinned(path, "pairs.txt")
        self.assertIn("is not LFW's pairs.txt", str(stop.exception.code))

    def test_pairs_in_folds(self):
        path = self.write("pairs.txt", "2 1\nAnn 1 2\nAnn 1 Bob 3\nCat 2 4\nDan 1 Eve 1\n")
        self.assertEqual(calibrate.read_pairs(path), [
            [(("Ann", 1), ("Ann", 2), 1), (("Ann", 1), ("Bob", 3), 0)],
            [(("Cat", 2), ("Cat", 4), 1), (("Dan", 1), ("Eve", 1), 0)]])

    def test_photo_path(self):
        self.assertEqual(calibrate.photo_path("/lfw", "Ann_Lee", 7), "/lfw/Ann_Lee/Ann_Lee_0007.jpg")

    def archive(self, member):
        """A gzipped tar in the test's folder holding one small file named
        MEMBER; its path."""
        path = os.path.join(self.folder.name, "lfw.tgz")
        with tarfile.open(path, "w:gz") as tar:
            info = tarfile.TarInfo(member)
            info.size = 3
            tar.addfile(info, io.BytesIO(b"jpg"))
        return path

    def test_archive_unpacked(self):
        out = os.path.join(self.folder.name, "out")
        photos = calibrate.unpack_photos(self.archive("lfw/Ann/Ann_0001.jpg"), out)
        self.assertEqual(photos, f"{out}/lfw")
        self.assertTrue(os.path.isfile(f"{out}/lfw/Ann/Ann_0001.jpg"))

    def test_archive_reaching_outside_refused(self):
        with self.assertRaises(tarfile.FilterError):
            calibrate.unpack_photos(self.archive("../outside.jpg"), os.path.join(self.folder.name, "out"))
        self.assertFalse(os.path.exists(os.path.join(self.folder.name, "outside.jpg")))


class TestFit(unittest.TestCase):
    """The logistic curve and its scores."""

    def test_curve_recovered(self):
        rng = np.random.default_rng(1)
        x = rng.uniform(-1, 1, 20000)
        y = (rng.random(x.size) < 1 / (1 + np.exp(-(6 * x - 1)))).astype(float)
        slope, intercept = calibrate.fit_logistic(x, y)
        self.assertAlmostEqual(slope, 6, delta=0.3)
        self.assertAlmostEqual(intercept, -1, delta=0.1)

    def test_scores_of_a_sure_curve(self):
        loss, brier, accuracy = calibrate.scores(100.0, 0.0, np.array([-1.0, 1.0]), np.array([0.0, 1.0]))
        self.assertLess(loss, 1e-10)
        self.assertLess(brier, 1e-10)
        self.assertEqual(accuracy, 1.0)

    def test_scores_of_an_even_curve(self):
        loss, brier, accuracy = calibrate.scores(0.0, 0.0, np.array([-1.0, 1.0]), np.array([0.0, 1.0]))
        self.assertAlmostEqual(loss, np.log(2))
        self.assertAlmostEqual(brier, 0.25)
        self.assertEqual(accuracy, 0.5)


if __name__ == "__main__":
    unittest.main()
