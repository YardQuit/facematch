# test_facematch.py --- Tests of facematch.py.
# Copyright (C) 2026 Michael A Jones.  GPL-3.0-or-later; see LICENSE.

"""Tests of facematch.py: its parts, its reports and its command line.

Run in the build container by ./build-appimage.sh --test. The tests that run
the models need FACEMATCH_MODELS, a folder of the two models and
calibration.json; those that look at real faces also need FACEMATCH_LFW, the
pinned lfw.tgz. Without them those tests are skipped. Besides that archive,
every file a test reads it makes itself, in a temporary folder.
"""

import contextlib
import io
import json
import math
import os
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zlib
from unittest import mock

import cv2
import numpy as np

import facematch

CALIBRATION = {"slope": 30.0, "intercept": -7.0, "source": "test curve"}


def unit(*numbers):
    """The vector NUMBERS made of unit length."""
    vector = np.array(numbers, dtype=float)
    return vector / np.linalg.norm(vector)


class StandInFaces:
    """Faces found without the models: each photo's (embedding, area) pairs
    given in advance; a photo named in UNREADABLE raises as a bad file does."""

    def __init__(self, photos, unreadable=()):
        """Faces given by PHOTOS, a dict of path to faces; paths in UNREADABLE fail."""
        self.photos = photos
        self.unreadable = unreadable

    def embeddings(self, path):
        """The faces given for PATH, or an error when it is unreadable."""
        if path in self.unreadable:
            raise ValueError("not a picture OpenCV reads")
        return self.photos[path]


def png_header(width, height):
    """The bytes of a PNG that says it is WIDTH x HEIGHT pixels, with no
    picture behind it."""
    def chunk(kind, data):
        """A PNG chunk of KIND holding DATA, with its length and checksum."""
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"")) + chunk(b"IEND", b""))


class TestLabel(unittest.TestCase):
    """The ODNI's words for a probability."""

    def test_each_band(self):
        for percent, words in [(99, "Almost certain"), (95, "Almost certain"), (94.9, "Very likely"),
                               (80, "Very likely"), (55, "Likely"), (50, "Even chance"), (45, "Even chance"),
                               (44.9, "Unlikely"), (20, "Unlikely"), (5, "Very unlikely"),
                               (4.9, "Almost no chance"), (1, "Almost no chance")]:
            self.assertEqual(facematch.label(percent), words, percent)


class TestProbability(unittest.TestCase):
    """A similarity made a probability by the curve."""

    def test_even_chance_where_the_curve_crosses_zero(self):
        self.assertAlmostEqual(facematch.probability(7.0 / 30.0, CALIBRATION), 0.5)

    def test_held_within_the_scale(self):
        self.assertEqual(facematch.probability(1.0, CALIBRATION), 0.99)
        self.assertEqual(facematch.probability(-1.0, CALIBRATION), 0.01)

    def test_steep_curve_does_not_overflow(self):
        steep = {"slope": 1000.0, "intercept": 0.0}
        self.assertEqual(facematch.probability(-1.0, steep), 0.01)
        self.assertEqual(facematch.probability(1.0, steep), 0.99)


# spreads where, at a similarity of 0.3, 80% of strangers and 30% of the person's own faces lie below
SPREAD = dict(CALIBRATION, different=list(np.linspace(-0.5, 0.5, 201)), same=list(np.linspace(0.0, 1.0, 201)))


class TestCrowdsAndTemplates(unittest.TestCase):
    """The probability for the best of several faces, and for a template of
    several masters."""

    def test_one_face_is_the_curve(self):
        for similarity in (-0.2, 0.2, 0.25, 0.3):
            self.assertAlmostEqual(facematch.probability(similarity, SPREAD, faces=1),
                                   facematch.probability(similarity, CALIBRATION))

    def test_best_of_several_faces(self):
        # z = 30 * 0.3 - 7 = 2; odds (e^2 * 0.8 + 4 * 0.3) / (5 * 0.8)
        odds = (math.exp(2) * 0.8 + 4 * 0.3) / (5 * 0.8)
        self.assertAlmostEqual(facematch.probability(0.3, SPREAD, faces=5), odds / (1 + odds))

    def test_more_faces_less_probable(self):
        found = [facematch.probability(0.28, SPREAD, faces=n) for n in (1, 2, 5, 30)]
        self.assertEqual(found, sorted(found, reverse=True))
        self.assertLess(found[-1], found[0])

    def test_below_every_stranger(self):
        # no stranger and none of the person's faces this low: the curve's odds (here 1) shared among N
        level = dict(SPREAD, intercept=18.0)
        self.assertAlmostEqual(facematch.probability(-0.6, level, faces=4), 0.25 / 1.25)

    def test_without_spreads_faces_change_nothing(self):
        self.assertEqual(facematch.probability(0.28, CALIBRATION, faces=30),
                         facematch.probability(0.28, CALIBRATION))

    def test_template_curve_chosen(self):
        templates = dict(CALIBRATION, templates=[{"masters": 2, "slope": 30.0, "intercept": -8.0},
                                                 {"masters": 3, "slope": 30.0, "intercept": -9.0}])
        def expected(intercept):
            return facematch.probability(0.3, dict(CALIBRATION, intercept=intercept))
        self.assertEqual(facematch.probability(0.3, templates, masters=1), expected(-7.0))
        self.assertEqual(facematch.probability(0.3, templates, masters=2), expected(-8.0))
        self.assertEqual(facematch.probability(0.3, templates, masters=7), expected(-9.0))

    def test_compare_counts_faces_and_masters(self):
        calibration = dict(SPREAD, templates=[{"masters": 2, "slope": 30.0, "intercept": -8.0}])
        near = unit(0.28, math.sqrt(1 - 0.28 ** 2))
        faces = StandInFaces({"m": [(unit(1, 0), 1.0)], "n": [(unit(1, 0), 1.0)],
                              "alone": [(near, 1.0)], "crowd": [(near, 1.0)] + [(unit(0, 1), 1.0)] * 9})
        one = {r["photo"]: r for r in facematch.compare(["m"], ["alone", "crowd"], faces, calibration)["results"]}
        self.assertEqual(one["alone"]["probability"], round(100 * facematch.probability(0.28, calibration), 1))
        self.assertEqual(one["crowd"]["probability"],
                         round(100 * facematch.probability(0.28, calibration, faces=10), 1))
        two = facematch.compare(["m", "n"], ["alone"], faces, calibration)
        self.assertEqual(two["results"][0]["probability"],
                         round(100 * facematch.probability(0.28, calibration, masters=2), 1))
        self.assertEqual(two["agreement_probability"], round(100 * facematch.probability(1.0, calibration), 1))


class TestModelsFolder(unittest.TestCase):
    """Where the models are looked for."""

    def test_given_folder_first(self):
        with mock.patch.dict(os.environ, {"APPDIR": "/app"}):
            self.assertEqual(facematch.models_folder("/given"), "/given")

    def test_inside_the_appimage(self):
        with tempfile.TemporaryDirectory() as app:
            os.makedirs(os.path.join(app, "usr/share/facematch/models"))
            with mock.patch.dict(os.environ, {"APPDIR": app}):
                self.assertEqual(facematch.models_folder(None), os.path.join(app, "usr/share/facematch/models"))

    def test_another_appimage_ignored(self):
        with tempfile.TemporaryDirectory() as app, mock.patch.dict(os.environ, {"APPDIR": app}):
            folder = facematch.models_folder(None)
        self.assertEqual(folder, os.path.join(os.path.dirname(os.path.abspath(facematch.__file__)), "models"))

    def test_beside_the_program(self):
        with mock.patch.dict(os.environ, clear=True):
            folder = facematch.models_folder(None)
        self.assertEqual(folder, os.path.join(os.path.dirname(os.path.abspath(facematch.__file__)), "models"))


class TestMainFace(unittest.TestCase):
    """A master photo's face is its largest."""

    def test_largest_taken(self):
        small, large = unit(1, 0), unit(0, 1)
        self.assertIs(facematch.main_face([(small, 100.0), (large, 900.0), (small, 400.0)]), large)


class TestCompare(unittest.TestCase):
    """The report of candidates compared with the masters' template."""

    def test_ranked_most_probable_first(self):
        faces = StandInFaces({"m": [(unit(1, 0, 0), 1.0)], "near": [(unit(1, 0.1, 0), 1.0)],
                              "far": [(unit(0, 1, 0), 1.0)]})
        report = facematch.compare(["m"], ["far", "near"], faces, CALIBRATION)
        self.assertEqual([r["photo"] for r in report["results"]], ["near", "far"])
        self.assertEqual(report["results"][0]["label"], "Almost certain")
        self.assertEqual(report["results"][1]["probability"], 1.0)
        self.assertEqual(report["errors"], [])

    def test_likeliest_face_of_a_candidate(self):
        faces = StandInFaces({"m": [(unit(1, 0), 1.0)], "group": [(unit(0, 1), 900.0), (unit(1, 0), 10.0)]})
        result = facematch.compare(["m"], ["group"], faces, CALIBRATION)["results"][0]
        self.assertEqual(result["faces"], 2)
        self.assertEqual(result["similarity"], 1.0)

    def test_masters_averaged_and_their_agreement(self):
        faces = StandInFaces({"a": [(unit(1, 0), 1.0)], "b": [(unit(0, 1), 1.0)], "c": [(unit(1, 1), 1.0)]})
        report = facematch.compare(["a", "b"], ["c"], faces, CALIBRATION)
        self.assertEqual(report["agreement"], 0.0)
        self.assertEqual(report["agreement_probability"], 1.0)
        self.assertEqual(report["results"][0]["similarity"], 1.0)

    def test_photos_without_faces_or_unreadable(self):
        faces = StandInFaces({"m": [(unit(1, 0), 1.0)], "none": [], "empty master": []}, unreadable={"bad"})
        report = facematch.compare(["empty master", "m"], ["none", "bad"], faces, CALIBRATION)
        self.assertEqual(report["results"], [])
        self.assertEqual(report["errors"], ["empty master: no face found in this master photo",
                                            "none: no face found", "bad: not a picture OpenCV reads"])

    def test_several_faces_in_a_master(self):
        faces = StandInFaces({"m": [(unit(1, 0), 100.0), (unit(0, 1), 50.0)], "c": [(unit(1, 0), 1.0)]})
        report = facematch.compare(["m"], ["c"], faces, CALIBRATION)
        self.assertEqual(report["errors"], ["m: 2 faces in this master photo; the largest taken"])
        self.assertEqual(report["results"][0]["similarity"], 1.0)

    def test_label_agrees_with_the_percentage_shown(self):
        # a similarity whose probability is 94.96%, shown as 95.0%
        similarity = (math.log(0.9496 / 0.0504) + 7.0) / 30.0
        faces = StandInFaces({"m": [(unit(1, 0), 1.0)], "c": [(unit(similarity, math.sqrt(1 - similarity ** 2)), 1.0)]})
        result = facematch.compare(["m"], ["c"], faces, CALIBRATION)["results"][0]
        self.assertEqual(result["probability"], 95.0)
        self.assertEqual(result["label"], "Almost certain")

    def test_ranked_by_similarity_where_probabilities_are_held(self):
        faces = StandInFaces({"m": [(unit(1, 0), 1.0)], "fair": [(unit(0.5, math.sqrt(0.75)), 1.0)],
                              "close": [(unit(0.9, math.sqrt(0.19)), 1.0)]})
        report = facematch.compare(["m"], ["fair", "close"], faces, CALIBRATION)
        self.assertEqual([r["probability"] for r in report["results"]], [99.0, 99.0])
        self.assertEqual([r["photo"] for r in report["results"]], ["close", "fair"])

    def test_face_that_cannot_be_measured(self):
        faces = StandInFaces({"m": [(unit(1, 0), 1.0)], "c": [(np.array([math.nan, math.nan]), 1.0)]})
        report = facematch.compare(["m"], ["c"], faces, CALIBRATION)
        self.assertEqual(report["results"], [])
        self.assertEqual(report["errors"], ["c: no face found that could be measured"])
        json.loads(json.dumps(report, allow_nan=False))

    def test_masters_that_cancel_out(self):
        faces = StandInFaces({"a": [(unit(1, 0), 1.0)], "b": [(unit(-1, 0), 1.0)], "c": [(unit(1, 0), 1.0)]})
        report = facematch.compare(["a", "b"], ["c"], faces, CALIBRATION)
        self.assertEqual(report["results"], [])
        self.assertEqual(report["errors"][-1], "the master photos' faces cancel out: nothing compared")
        json.loads(json.dumps(report, allow_nan=False))

    def test_repeated_photos_compared_once(self):
        faces = StandInFaces({"a": [(unit(1, 0), 1.0)], "c": [(unit(1, 0), 1.0)]})
        report = facematch.compare(["a", "a"], ["c", "c"], faces, CALIBRATION)
        self.assertEqual(report["masters"], ["a"])
        self.assertNotIn("agreement", report)
        self.assertEqual([r["photo"] for r in report["results"]], ["c"])

    def test_one_photo_under_two_names_compared_once(self):
        faces = StandInFaces({"a": [(unit(1, 0), 1.0)], "c": [(unit(1, 0), 1.0)]})
        with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder):
            report = facematch.compare(["a", "./a", os.path.join(folder, "a")], ["c"], faces, CALIBRATION)
        self.assertEqual(report["masters"], ["a"])
        self.assertNotIn("agreement", report)

    def test_no_master_with_a_face(self):
        report = facematch.compare(["m"], ["c"], StandInFaces({"m": []}), CALIBRATION)
        self.assertEqual(report, {"masters": ["m"], "results": [],
                                  "errors": ["m: no face found in this master photo",
                                             "no master photo with a face: nothing compared"]})


class TestPublicSurface(unittest.TestCase):
    """What other programs rely on: the options and the two reports. A change
    here is a new major version."""

    def test_options(self):
        options = {o for action in facematch.command_line()._actions for o in action.option_strings}
        self.assertEqual(options, {"-h", "--help", "--master", "--candidate", "--detection-confidence",
                                   "--models", "--json", "--version"})

    def test_json_report_keys(self):
        faces = StandInFaces({"a": [(unit(1, 0), 1.0)], "b": [(unit(1, 0.2), 1.0)], "c": [(unit(1, 0), 1.0)]})
        report = json.loads(json.dumps(facematch.compare(["a", "b"], ["c"], faces, CALIBRATION)))
        self.assertEqual(set(report), {"masters", "model", "detector", "calibration", "results", "errors",
                                       "agreement", "agreement_probability"})
        self.assertEqual(set(report["results"][0]), {"photo", "faces", "similarity", "probability", "label"})
        self.assertEqual(report["calibration"], "test curve")

    def test_text_report_lines(self):
        report = {"masters": ["a.jpg", "b.jpg"], "agreement": 0.61234, "agreement_probability": 99.0,
                  "errors": ["x.jpg: no face found"],
                  "results": [{"photo": "c.jpg", "faces": 1, "similarity": 0.5, "probability": 99.0,
                               "label": "Almost certain"},
                              {"photo": "d.jpg", "faces": 2, "similarity": 0.01, "probability": 1.0,
                               "label": "Almost no chance"}]}
        self.assertEqual(facematch.text_report(report).split("\n"), [
            "master: a.jpg",
            "master: b.jpg",
            "agreement: 0.6123 (99.0% one person)",
            "warning: x.jpg: no face found",
            " 99.0%  Almost certain    similarity 0.5000  c.jpg",
            "  1.0%  Almost no chance  similarity 0.0100  d.jpg"])

    def test_version(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as stop:
            facematch.main(["--version"])
        self.assertEqual(stop.exception.code, 0)
        self.assertEqual(out.getvalue(), f"facematch {facematch.VERSION}\n")


class TestCommandLine(unittest.TestCase):
    """What the command line refuses."""

    def test_detection_confidence_out_of_range(self):
        for value in ("0", "1.5", "-0.1"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
                facematch.main(["--master", "a", "--candidate", "b", "--detection-confidence", value])
            self.assertEqual(stop.exception.code, 2, value)

    def test_models_not_found(self):
        with tempfile.TemporaryDirectory() as empty:
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                status = facematch.main(["--master", "a", "--candidate", "b", "--models", empty])
        self.assertEqual(status, 2)
        self.assertIn(f"the models could not be loaded from {empty}", err.getvalue())


class TestReadPhoto(unittest.TestCase):
    """How a photo is decoded."""

    def setUp(self):
        """A temporary folder of the test's own, gone when it ends."""
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def path(self, name):
        """NAME in the test's own folder."""
        return os.path.join(self.folder.name, name)

    def test_small_photo_whole(self):
        cv2.imwrite(self.path("small.png"), np.zeros((30, 40, 3), np.uint8))
        self.assertEqual(facematch.read_photo(self.path("small.png")).shape, (30, 40, 3))

    def test_large_photo_reduced(self):
        cv2.imwrite(self.path("wide.jpg"), np.zeros((100, 9000, 3), np.uint8))
        self.assertEqual(facematch.read_photo(self.path("wide.jpg")).shape, (25, 2250, 3))

    def test_over_a_gigapixel_refused(self):
        with open(self.path("huge.png"), "wb") as f:
            f.write(png_header(40000, 30000))
        with self.assertRaisesRegex(ValueError, "over a gigapixel"):
            facematch.read_photo(self.path("huge.png"))

    def test_not_a_picture(self):
        with open(self.path("notes.jpg"), "w") as f:
            f.write("no picture here")
        with self.assertRaisesRegex(ValueError, "not a photo facematch reads"):
            facematch.read_photo(self.path("notes.jpg"))

    def test_no_such_file(self):
        with self.assertRaisesRegex(ValueError, "no such file"):
            facematch.read_photo(self.path("gone.jpg"))

    def test_formats_read(self):
        for name in ("p.jpg", "p.png", "p.webp", "p.bmp"):
            cv2.imwrite(self.path(name), np.zeros((30, 40, 3), np.uint8))
            self.assertEqual(facematch.read_photo(self.path(name)).shape, (30, 40, 3), name)

    def test_camera_jpeg_with_a_preview_read(self):
        from PIL import Image
        photo, preview = Image.new("RGB", (40, 30)), Image.new("RGB", (20, 15))
        photo.save(self.path("camera.jpg"), format="MPO", save_all=True, append_images=[preview])
        with Image.open(self.path("camera.jpg")) as written:
            self.assertEqual(written.format, "MPO")
        self.assertEqual(facematch.read_photo(self.path("camera.jpg")).shape, (30, 40, 3))

    def test_other_formats_refused(self):
        cv2.imwrite(self.path("p.tif"), np.zeros((30, 40, 3), np.uint8))
        with self.assertRaisesRegex(ValueError, "TIFF is not a format facematch reads"):
            facematch.read_photo(self.path("p.tif"))

    def test_grey_alpha_and_16_bit_made_colour(self):
        cv2.imwrite(self.path("grey.png"), np.zeros((30, 40), np.uint8))
        cv2.imwrite(self.path("alpha.png"), np.zeros((30, 40, 4), np.uint8))
        cv2.imwrite(self.path("deep.png"), np.zeros((30, 40, 3), np.uint16))
        for name in ("grey.png", "alpha.png", "deep.png"):
            image = facematch.read_photo(self.path(name))
            self.assertEqual((image.shape, image.dtype), ((30, 40, 3), np.uint8), name)


class TestOffline(unittest.TestCase):
    """Nothing the engine loads looks for updates on the internet."""

    def test_update_check_turned_off(self):
        env = {k: v for k, v in os.environ.items() if k != "NO_ALBUMENTATIONS_UPDATE"}
        said = subprocess.run([sys.executable, "-I", "-c", "import os, sys; sys.path.insert(0, sys.argv[1]); "
                               "import facematch; print(os.environ.get('NO_ALBUMENTATIONS_UPDATE'))",
                               os.path.dirname(os.path.abspath(facematch.__file__))],
                              env=env, capture_output=True, text=True, check=True).stdout
        self.assertEqual(said.strip(), "1")


MODELS = os.environ.get("FACEMATCH_MODELS")
LFW = os.environ.get("FACEMATCH_LFW")


@unittest.skipUnless(MODELS, "FACEMATCH_MODELS names no folder of models")
class TestWithModels(unittest.TestCase):
    """The engine with its real models."""

    def setUp(self):
        """A temporary folder of the test's own, gone when it ends."""
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def run_json(self, *argv):
        """The JSON report of facematch run with ARGV and the models."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(facematch.main([*argv, "--models", MODELS, "--json"]), 0)
        return json.loads(out.getvalue())

    def test_no_face_in_a_blank_photo(self):
        blank = os.path.join(self.folder.name, "blank.png")
        cv2.imwrite(blank, np.full((480, 640, 3), 128, np.uint8))
        report = self.run_json("--master", blank, "--candidate", blank)
        self.assertEqual(report["errors"][-1], "no master photo with a face: nothing compared")

    def lfw_photo(self, name):
        """The LFW photo NAME, unpacked into the test's folder; its path."""
        with tarfile.open(LFW, "r:gz") as tar:
            tar.extract(name, self.folder.name, filter="data")
        return os.path.join(self.folder.name, name)

    @unittest.skipUnless(LFW, "FACEMATCH_LFW names no lfw.tgz")
    def test_large_photo_looked_at_smaller(self):
        original = self.lfw_photo("lfw/Tony_Blair/Tony_Blair_0001.jpg")
        canvas = np.full((1000, 1500, 3), 128, np.uint8)
        canvas[400:650, 700:950] = cv2.imread(original)
        large = os.path.join(self.folder.name, "large.png")
        cv2.imwrite(large, canvas)
        report = self.run_json("--master", original, "--candidate", large)
        # landmarks found at 0.43 of the size are a little coarser; a wrong scale would match far worse
        self.assertGreater(report["results"][0]["similarity"], 0.9)

    @unittest.skipUnless(LFW, "FACEMATCH_LFW names no lfw.tgz")
    def test_orientation_taken_from_exif(self):
        from PIL import Image
        original = self.lfw_photo("lfw/Tony_Blair/Tony_Blair_0001.jpg")
        sideways = os.path.join(self.folder.name, "sideways.jpg")
        with Image.open(original) as photo:
            exif = Image.Exif()
            exif[0x0112] = 6  # shown turned a quarter clockwise
            photo.transpose(Image.Transpose.ROTATE_90).save(sideways, exif=exif, quality=95)
        report = self.run_json("--master", original, "--candidate", sideways)
        self.assertGreater(report["results"][0]["similarity"], 0.9)

    @unittest.skipUnless(LFW, "FACEMATCH_LFW names no lfw.tgz")
    def test_same_person_ranked_above_another(self):
        names = ["lfw/George_W_Bush/George_W_Bush_0001.jpg", "lfw/George_W_Bush/George_W_Bush_0002.jpg",
                 "lfw/Tony_Blair/Tony_Blair_0001.jpg"]
        with tarfile.open(LFW, "r:gz") as tar:
            for name in names:
                tar.extract(name, self.folder.name, filter="data")
        master, same, other = (os.path.join(self.folder.name, n) for n in names)
        report = self.run_json("--master", master, "--candidate", other, same)
        self.assertEqual(report["errors"], [])
        self.assertEqual([r["photo"] for r in report["results"]], [same, other])
        self.assertGreater(report["results"][0]["probability"], 95)
        self.assertLess(report["results"][1]["probability"], 5)


if __name__ == "__main__":
    unittest.main()
