# test_calibrate.py --- Tests of calibrate.py.
# Copyright (C) 2026 Michael A Jones.  GPL-3.0-or-later; see LICENSE.

"""Tests of calibrate.py: reading LFW's files safely and fitting the curve.

Run in the build container by ./build-appimage.sh --test. Every file a test
reads it makes itself, in a temporary folder.
"""

import contextlib
import hashlib
import io
import json
import math
import os
import tarfile
import tempfile
import unittest
from unittest import mock

import numpy as np

import calibrate
import facematch


class TestFiles(unittest.TestCase):
    """LFW's archive and pairs.txt."""

    def setUp(self):
        """A temporary folder of the test's own, gone when it ends."""
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def write(self, name, text):
        """A file NAME in the test's own folder holding TEXT; its path."""
        path = os.path.join(self.folder.name, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def test_pinned_file_accepted(self):
        pinned = io.BytesIO(b"1 1\n")
        with mock.patch.dict(calibrate.PINNED, {"pairs.txt": calibrate.sha256(pinned)}):
            calibrate.check_pinned(pinned, "pairs.txt")
        self.assertEqual(pinned.tell(), 0)

    def test_other_file_refused(self):
        with self.assertRaises(SystemExit) as stop:
            calibrate.check_pinned(io.BytesIO(b"1 1\n"), "pairs.txt")
        self.assertIn("is not LFW's pairs.txt", str(stop.exception.code))

    def test_pairs_in_folds(self):
        text = io.StringIO("2 1\nAnn 1 2\nAnn 1 Bob 3\nCat 2 4\nDan 1 Eve 1\n")
        self.assertEqual(calibrate.read_pairs(text), [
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
        with open(self.archive("lfw/Ann/Ann_0001.jpg"), "rb") as archive:
            photos = calibrate.unpack_photos(archive, out)
        self.assertEqual(photos, f"{out}/lfw")
        self.assertTrue(os.path.isfile(f"{out}/lfw/Ann/Ann_0001.jpg"))

    def test_archive_reaching_outside_refused(self):
        with open(self.archive("../outside.jpg"), "rb") as archive, self.assertRaises(tarfile.FilterError):
            calibrate.unpack_photos(archive, os.path.join(self.folder.name, "out"))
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

    def test_separated_pairs_refused(self):
        with self.assertRaisesRegex(calibrate.NoBestCurve, "separate"):
            calibrate.fit_logistic(np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.0, 0.0, 1.0, 1.0]))

    def test_touching_pairs_refused(self):
        with self.assertRaisesRegex(calibrate.NoBestCurve, "separate"):
            calibrate.fit_logistic(np.array([0.1, 0.2, 0.2, 0.3]), np.array([0.0, 0.0, 1.0, 1.0]))

    def test_pairs_of_one_kind_refused(self):
        with self.assertRaisesRegex(calibrate.NoBestCurve, "only pairs of one kind"):
            calibrate.fit_logistic(np.array([0.1, 0.2, 0.3]), np.array([0.0, 0.0, 0.0]))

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


class StandInFaces:
    """Faces found without the models: a photo's embedding from the number
    in its name and the person's offset in ANGLES, none for Nobody's."""

    ANGLES = {"Ann": 0.0, "Bob": 3.0, "Cat": 0.05}

    def __init__(self, folder, confidence):
        """Take the arguments of facematch.Faces and need none of them."""

    def embeddings(self, path):
        """One face for PATH: photo n of a person at an angle of n/10 past
        the person's own."""
        person, number = os.path.basename(path)[:-4].rsplit("_", 1)
        if person == "Nobody":
            return []
        angle = int(number) / 10 + self.ANGLES[person]
        return [(np.array([np.cos(angle), np.sin(angle)]), 1.0)]


class TestCalibrate(unittest.TestCase):
    """A whole run of the fit, on stand-in faces."""

    def run_folds(self, lines):
        """The result calibrate writes for the pairs LINES; its JSON as a dict."""
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(facematch, "Faces", StandInFaces), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            out = os.path.join(folder, "calibration.json")
            calibrate.calibrate(folder, calibrate.read_pairs(io.StringIO(lines)), "models", out)
            with open(out, encoding="utf-8") as f:
                return json.load(f)

    def test_fold_without_faces_skipped(self):
        same = [f"Ann {a} {a + d}" for a, d in [(1, 1), (2, 3), (1, 4), (3, 9)]]
        # Cat looks like Ann, so the folds are not cleanly separated
        other = ["Ann 1 Cat 1", "Ann 2 Bob 5", "Ann 4 Cat 4", "Ann 9 Bob 3"]
        nobody = ["Nobody 1 2", "Nobody 3 4", "Nobody 1 Nobody 5", "Nobody 2 Nobody 6"]
        lines = "3 2\n" + "\n".join(same[:2] + other[:2] + same[2:] + other[2:] + nobody) + "\n"
        result = self.run_folds(lines)
        self.assertEqual((result["pairs"], result["skipped"]), (8, 4))



class CrowdFaces:
    """Faces found without the models, for made-up people: each person at an
    angle of their own, each photo of them scattered up to 0.7 from it."""

    def __init__(self, folder, confidence):
        """Take the arguments of facematch.Faces and need none of them."""

    def embeddings(self, path):
        """One face for PATH, a unit vector at its person's angle plus its photo's scatter."""
        person, number = os.path.basename(path)[:-4].rsplit("_", 1)
        angle = int(hashlib.sha256(person.encode()).hexdigest()[:8], 16) / 2 ** 32 * 2 * math.pi
        angle += (int(number) * 7919 % 100) / 100 * 1.4 - 0.7
        return [(np.array([math.cos(angle), math.sin(angle)]), 1.0)]


class TestTemplatesAndCrowds(unittest.TestCase):
    """Curves for templates of several masters, and the check on crowds."""

    @classmethod
    def setUpClass(cls):
        """One run of calibrate over 80 made-up people of 3 to 9 photos each."""
        with tempfile.TemporaryDirectory() as folder:
            people = {f"P{i:02d}": 3 + i % 7 for i in range(80)}
            for name, count in people.items():
                os.makedirs(os.path.join(folder, name))
                for k in range(1, count + 1):
                    open(os.path.join(folder, name, f"{name}_{k:04d}.jpg"), "w").close()
            same = [f"P{i:02d} 1 {2 + i % (people[f'P{i:02d}'] - 1)}" for i in range(20)]
            other = [f"P{i:02d} 1 P{i + 40:02d} {1 + i % 3}" for i in range(20)]
            lines = "2 10\n" + "\n".join(same[:10] + other[:10] + same[10:] + other[10:]) + "\n"
            out = os.path.join(folder, "calibration.json")
            with mock.patch.object(facematch, "Faces", CrowdFaces), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                calibrate.calibrate(folder, calibrate.read_pairs(io.StringIO(lines)), "models", out)
            with open(out, encoding="utf-8") as f:
                cls.result = json.load(f)

    def test_spreads_of_one_face(self):
        for kind in ("same", "different"):
            spread = self.result[kind]
            self.assertEqual(len(spread), 201)
            self.assertEqual(spread, sorted(spread))

    def test_a_curve_for_each_template_size(self):
        self.assertEqual([t["masters"] for t in self.result["templates"]], list(calibrate.TEMPLATE_SIZES))
        for entry in self.result["templates"]:
            self.assertGreater(entry["pairs"], 0)
            self.assertEqual(len(entry["same"]), 201)

    def test_crowds_scored_better_counting_their_faces(self):
        crowd = [c for c in self.result["crowds"] if c["masters"] == 1 and c["faces"] == 30][0]
        self.assertLess(crowd["counting_faces"]["log_loss"], crowd["as_one_face"]["log_loss"])
        alone = [c for c in self.result["crowds"] if c["masters"] == 1 and c["faces"] == 1][0]
        self.assertEqual(alone["counting_faces"], alone["as_one_face"])

    def test_crowds_scored_as_1_1_0_gave_them(self):
        for crowd in self.result["crowds"]:
            self.assertEqual(set(crowd["as_in_1_1_0"]), {"log_loss", "brier"})


if __name__ == "__main__":
    unittest.main()
