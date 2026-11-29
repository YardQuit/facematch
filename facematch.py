#!/usr/bin/env python3
# facematch.py --- Faces in candidate photos compared with master photos' face.
# Copyright (C) 2026 Michael A Jones.  GPL-3.0-or-later; see LICENSE.

"""Faces in candidate photos compared with master photos' face.

Finds the faces in one or more master photos of one person and in each
candidate photo, and says for each candidate how probable it is that it
shows the same person: the probability, its words on the ODNI's scale
(Almost certain ... Almost no chance) and the cosine similarity behind it,
the candidates ranked most probable first.

Faces are found with YuNet (OpenCV Zoo, MIT), aligned on their five
landmarks with InsightFace's norm_crop, and made 512 numbers by AuraFace-v1
(fal, Apache 2.0) through InsightFace's ArcFace runner. Several masters are
averaged into one template. A similarity becomes a probability by the
logistic curves in calibration.json, fitted on LFW at even odds
(calibrate.py): one for one face against one, others for templates of 2 to
5 masters, the likeliest of several faces in a photo weighed against the
best of as many strangers.

Usage: facematch --master PHOTO [--master PHOTO...] --candidate PHOTO... [--json]
                 [--detection-confidence 0.7] [--models DIR]
       facematch --version
"""

import argparse
import json
import math
import os
import sys

# InsightFace loads albumentations, which otherwise looks for updates on the internet
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import cv2
import numpy as np
from insightface.model_zoo.arcface_onnx import ArcFaceONNX
from insightface.utils.face_align import norm_crop

# a few threads: each costs address space, which the sandbox holds the engine to
cv2.setNumThreads(4)

VERSION = "1.2.1"

DETECTOR = "face_detection_yunet_2023mar.onnx"
RECOGNISER = "glintr100.onnx"

# The ODNI's words of estimative probability (ICD 203), each with the least
# probability, in percent, it is said for.
LABELS = [(95, "Almost certain"), (80, "Very likely"), (55, "Likely"), (45, "Even chance"),
          (20, "Unlikely"), (5, "Very unlikely"), (0, "Almost no chance")]


def label(percent):
    """The ODNI's words for a probability of PERCENT."""
    for least, words in LABELS:
        if percent >= least:
            return words


def models_folder(given):
    """The folder of the models: GIVEN, else inside this program's AppImage
    ($APPDIR/usr/share/facematch/models, when there is one: APPDIR may be
    another AppImage's that started this program), else models/ beside this
    file."""
    if given:
        return given
    inside = os.path.join(os.environ.get("APPDIR", ""), "usr/share/facematch/models")
    if os.environ.get("APPDIR") and os.path.isdir(inside):
        return inside
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


class Faces:
    """The detector and the recogniser, loaded once."""

    def __init__(self, folder, confidence):
        """Load the models from FOLDER; a face counts when the detector is at
        least CONFIDENCE (above 0, at most 1) sure of it."""
        self.detector = cv2.FaceDetectorYN.create(os.path.join(folder, DETECTOR), "", (320, 320),
                                                  score_threshold=confidence, nms_threshold=0.3, top_k=50)
        self.recogniser = ArcFaceONNX(model_file=os.path.join(folder, RECOGNISER))
        self.recogniser.prepare(ctx_id=-1)

    def embeddings(self, path):
        """Each face in the photo at PATH as (embedding, area), the embedding of
        unit length, the area of the face's box in pixels; an error when it
        cannot be read."""
        image = read_photo(path)
        faces = []
        for row in self.detect(image):
            landmarks = row[4:14].reshape(5, 2).astype(np.float32)
            aligned = norm_crop(image, landmark=landmarks, image_size=112)
            vector = self.recogniser.get_feat(aligned).flatten()
            faces.append((vector / np.linalg.norm(vector), float(row[2] * row[3])))
        return faces

    def detect(self, image):
        """The faces YuNet finds in IMAGE, each a row of its box, landmarks
        and score in IMAGE's own pixels. It finds faces of moderate size, so a
        large photo is looked at made smaller, its longest side 640 pixels,
        then 1280 or 320 when that finds none; the faces are then aligned on
        the photo itself, nothing of it lost."""
        height, width = image.shape[:2]
        for side in (640, 1280, 320):
            scale = min(1.0, side / max(height, width))
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            small = image if scale == 1.0 else cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            self.detector.setInputSize((small.shape[1], small.shape[0]))
            _, found = self.detector.detect(small)
            if found is not None and len(found):
                found = found.copy()
                found[:, :14] /= scale
                return found
            if scale == 1.0:
                break
        return []


# The longest side a photo is decoded at: a face is compared at 112 pixels, so
# more only costs memory (a 108-megapixel photo takes 324 MB decoded whole).
LONGEST_DECODED = 4000

# The kinds of photo read, as Pillow names them: OpenCV reads many more, but
# each decoder is code that untrusted files reach. MPO is a JPEG with more
# images after the first (a camera's preview, a phone's depth map), which
# OpenCV decodes as the JPEG it starts with.
FORMATS = {"JPEG", "MPO", "PNG", "WEBP", "BMP"}
READ = "JPEG, PNG, WebP or BMP"

REDUCED = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4,
           8: cv2.IMREAD_REDUCED_COLOR_8}


def read_photo(path):
    """The photo at PATH decoded, its orientation as it says: a large one at a
    half, a quarter or an eighth of its size, so that its longest side is at
    most LONGEST_DECODED pixels where that can be done; an error when it is
    missing, of a kind not in FORMATS, over a gigapixel or cannot be decoded."""
    if not os.path.isfile(path):
        raise ValueError("no such file")
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None  # only the header is read, its size checked here
    try:
        with Image.open(path) as header:
            kind, (width, height) = header.format, header.size
    except Exception:
        raise ValueError(f"not a photo facematch reads ({READ})") from None
    if kind not in FORMATS:
        raise ValueError(f"{kind} is not a format facematch reads ({READ})")
    if width * height > 1_000_000_000:
        raise ValueError(f"{width} x {height} pixels, over a gigapixel: not read")
    factor = next((f for f in (1, 2, 4, 8) if max(width, height) / f <= LONGEST_DECODED), 8)
    image = cv2.imread(path, REDUCED[factor])
    if image is None:
        raise ValueError(f"not a photo facematch reads ({READ})")
    return image


def main_face(found):
    """The embedding of the main face of a photo's FOUND faces: the largest."""
    # the person a photo is of stands nearest; the detector may be surer of a sharp face behind
    return max(found, key=lambda f: f[1])[0]


def load_calibration(folder):
    """The logistic curve turning a similarity into a probability, from
    calibration.json in FOLDER: a dict with slope and intercept."""
    with open(os.path.join(folder, "calibration.json"), encoding="utf-8") as f:
        return json.load(f)


def curve(calibration, masters):
    """The entry of CALIBRATION for a template of MASTERS photos: the one in
    its "templates" for the most masters not above MASTERS, else its own."""
    fitting = [t for t in calibration.get("templates", []) if t["masters"] <= masters]
    return max(fitting, key=lambda t: t["masters"]) if fitting else calibration


def share_below(similarity, quantiles):
    """The share of the similarities whose evenly spaced QUANTILES are given
    that lie below SIMILARITY, between the quantiles by straight lines."""
    return float(np.interp(similarity, quantiles, np.linspace(0.0, 1.0, len(quantiles))))


def probability(similarity, calibration, faces=1, masters=1):
    """The probability, 0.01 to 0.99, that the likeliest of FACES faces in a
    photo, SIMILARITY alike to a template of MASTERS photos, is the person's,
    held within the ODNI's scale.

    The curve gives the odds for one face. Of several faces at most one is
    the person, and the best of many strangers is more alike than one: with
    F0 and F1 the shares of strangers' and of the person's own faces below
    SIMILARITY, the odds are (odds1 * F0 + (FACES - 1) * F1) / (FACES * F0).
    Without those shares in CALIBRATION, FACES changes nothing."""
    entry = curve(calibration, masters)
    # z is held to +-50, past which exp overflows and the answer is the same
    odds = math.exp(max(-50.0, min(50.0, entry["slope"] * similarity + entry["intercept"])))
    if faces > 1 and "different" in entry:
        # below every stranger seen, F0 is taken as half a step of its quantiles
        f0 = max(share_below(similarity, entry["different"]), 0.5 / (len(entry["different"]) - 1))
        odds = (odds * f0 + (faces - 1) * share_below(similarity, entry["same"])) / (faces * f0)
    # no calibration on a few thousand pairs supports a certainty beyond the scale
    return min(0.99, max(0.01, odds / (1.0 + odds)))


def once(paths):
    """PATHS in order, each file only under the first of its names."""
    return list({os.path.realpath(p): p for p in reversed(paths)}.values())[::-1]


def average(embeddings):
    """The template of several EMBEDDINGS of one person: their mean, made of
    unit length; None when they cancel out."""
    mean = np.mean(embeddings, axis=0)
    norm = np.linalg.norm(mean)
    return mean / norm if norm >= 1e-6 else None


def measured(found):
    """The faces of FOUND whose embeddings are finite numbers: a degenerate
    face can come out of the recogniser as NaN."""
    return [f for f in found if np.all(np.isfinite(f[0]))]


def compare(masters, candidates, faces, calibration):
    """The report comparing the photos CANDIDATES with the template of the
    photos MASTERS (paths, each photo taken once under the first name given
    for it), as a dict ready for JSON."""
    masters, candidates = once(masters), once(candidates)
    errors = []
    template = []
    for path in masters:
        try:
            found = faces.embeddings(path)
        except Exception as e:  # a photo OpenCV cannot read
            errors.append(f"{path}: {e}")
            continue
        if not found:
            errors.append(f"{path}: no face found in this master photo")
            continue
        found = measured(found)
        if not found:
            errors.append(f"{path}: no face found that could be measured in this master photo")
            continue
        if len(found) > 1:
            errors.append(f"{path}: {len(found)} faces in this master photo; the largest taken")
        template.append(main_face(found))
    if not template:
        return {"masters": masters, "results": [], "errors": errors + ["no master photo with a face: nothing compared"]}
    agreement = None
    if len(template) > 1:
        agreement = min(float(np.dot(a, b)) for i, a in enumerate(template) for b in template[i + 1:])
    mean = average(template)
    if mean is None:
        return {"masters": masters, "results": [],
                "errors": errors + ["the master photos' faces cancel out: nothing compared"]}
    results = []
    for path in candidates:
        try:
            found = faces.embeddings(path)
        except Exception as e:
            errors.append(f"{path}: {e}")
            continue
        if not found:
            errors.append(f"{path}: no face found")
            continue
        count, found = len(found), measured(found)
        if not found:
            errors.append(f"{path}: no face found that could be measured")
            continue
        similarity = max(float(np.dot(mean, f[0])) for f in found)
        # the words are those of the percentage shown
        percent = round(100.0 * probability(similarity, calibration, len(found), len(template)), 1)
        results.append({"photo": path, "faces": count, "similarity": round(similarity, 4),
                        "probability": percent, "label": label(percent)})
    # held at 99% and 1%, many are ranked by their similarity
    results.sort(key=lambda r: (r["probability"], r["similarity"]), reverse=True)
    report = {"masters": masters, "model": "AuraFace-v1", "detector": "YuNet 2023mar",
              "calibration": calibration.get("source", ""), "results": results, "errors": errors}
    if agreement is not None:
        report["agreement"] = round(agreement, 4)
        report["agreement_probability"] = round(100.0 * probability(agreement, calibration), 1)
    return report


def text_report(report):
    """REPORT as lines of text, for a terminal."""
    lines = [f"master: {m}" for m in report["masters"]]
    if "agreement" in report:
        lines.append(f"agreement: {report['agreement']:.4f} ({report['agreement_probability']:.1f}% one person)")
    for e in report["errors"]:
        lines.append(f"warning: {e}")
    for r in report["results"]:
        lines.append(f"{r['probability']:5.1f}%  {r['label']:<17} similarity {r['similarity']:.4f}  {r['photo']}")
    return "\n".join(lines)


def command_line():
    """The parser of facematch's command line, its options the public surface."""
    parser = argparse.ArgumentParser(prog="facematch", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--master", action="append", required=True, metavar="PHOTO",
                        help="a photo of the person looked for; several are averaged into one template")
    parser.add_argument("--candidate", nargs="+", required=True, metavar="PHOTO", help="the photos compared")
    parser.add_argument("--detection-confidence", type=float, default=0.7,
                        help="how sure the detector must be for a face to count, above 0 and at most 1")
    parser.add_argument("--models", help="the folder of the models and calibration.json")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument("--version", action="version", version=f"facematch {VERSION}")
    return parser


def main(argv=None):
    """Compare the photos named on the command line ARGV (sys.argv's when None)
    and print the report; the exit status."""
    parser = command_line()
    args = parser.parse_args(argv)
    if not 0 < args.detection_confidence <= 1:
        parser.error("--detection-confidence must be above 0 and at most 1")
    folder = models_folder(args.models)
    try:
        faces = Faces(folder, args.detection_confidence)
        calibration = load_calibration(folder)
    except Exception as e:
        print(f"facematch: the models could not be loaded from {folder}: {e}", file=sys.stderr)
        return 2
    report = compare(args.master, args.candidate, faces, calibration)
    print(json.dumps(report) if args.json else text_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
