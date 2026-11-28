#!/usr/bin/env python3
# calibrate.py --- Fit how a similarity becomes a probability, on LFW's labelled pairs.
# Copyright (C) 2026 Michael A Jones.  GPL-3.0-or-later; see LICENSE.

"""Fit how a similarity becomes a probability, on LFW's labelled pairs.

Runs facematch's own pipeline (YuNet, norm_crop, AuraFace) over LFW's
standard protocol, pairs.txt: ten folds of 300 pairs of one person and 300
of two. For each fold a logistic curve P(same | similarity) is fitted on the
other nine and scored on it (log loss, Brier score, accuracy at 50%), so the
report says how well the probabilities hold on photos the curve never saw;
then the curve fitted on all 6000 is written as calibration.json. The pairs
are half the same person, so the probabilities are at even odds.

LFW's archive and pairs.txt are checked against the SHA-256 sums in PINNED
before anything is read, each read from the same open file it was checked
on, and the archive is unpacked into a temporary folder that goes when the
run ends.

Usage: calibrate.py --lfw lfw.tgz --pairs pairs.txt --models DIR --out calibration.json
"""

import argparse
import hashlib
import io
import json
import sys
import tarfile
import tempfile
from datetime import date

import numpy as np

import facematch

# SHA-256 of LFW's lfw.tgz and pairs.txt, as scikit-learn pins them for the
# figshare copies (ndownloader.figshare.com/files/5976018 and 5976006); the
# original site, vis-www.cs.umass.edu/lfw/, is gone.
PINNED = {"lfw.tgz": "055f7d9c632d7370e6fb4afc7468d40f970c34a80d4c6f50ffec63f5a8d536c0",
          "pairs.txt": "ea42330c62c92989f9d7c03237ed5d591365e89b3e649747777b70e692dc1592"}


def sha256(f):
    """The SHA-256 of the open binary file F from its start, as hexadecimal
    digits; F is left at its start."""
    digest = hashlib.sha256()
    f.seek(0)
    for block in iter(lambda: f.read(1 << 20), b""):
        digest.update(block)
    f.seek(0)
    return digest.hexdigest()


def check_pinned(f, name):
    """Stop with a message unless the open binary file F has the SHA-256 that
    PINNED gives for NAME; F is left at its start, to be read as checked."""
    found = sha256(f)
    if found != PINNED[name]:
        sys.exit(f"calibrate.py: {getattr(f, 'name', name)} is not LFW's {name}: "
                 f"SHA-256 {found}, expected {PINNED[name]}")


def unpack_photos(archive, folder):
    """Unpack LFW's open ARCHIVE file into FOLDER and return the folder of its
    photos, one folder a person. Only plain files and folders are taken."""
    with tarfile.open(fileobj=archive, mode="r:gz") as tar:
        tar.extractall(folder, filter="data")
    return f"{folder}/lfw"


def read_pairs(f):
    """LFW's pairs.txt, open as text F, as a list of folds, each a list of
    (photo, photo, same)."""
    folds, size = (int(n) for n in f.readline().split())
    rows = [line.split() for line in f if line.strip()]
    pairs = []
    for row in rows:
        if len(row) == 3:
            pairs.append(((row[0], int(row[1])), (row[0], int(row[2])), 1))
        else:
            pairs.append(((row[0], int(row[1])), (row[2], int(row[3])), 0))
    return [pairs[i * 2 * size:(i + 1) * 2 * size] for i in range(folds)]


def photo_path(lfw, person, number):
    """The path of PERSON's photo NUMBER under the LFW folder LFW."""
    return f"{lfw}/{person}/{person}_{number:04d}.jpg"


class NoBestCurve(Exception):
    """The pairs given admit no best logistic curve."""


def fit_logistic(x, y, steps=200):
    """The slope and intercept of the logistic curve best fitting labels Y
    (0 or 1) on X, by Newton's method on the log likelihood; an error when
    X separates the labels, so that no curve fits best (NoBestCurve)."""
    if not len(y) or y.min() == y.max():
        raise NoBestCurve("only pairs of one kind: no curve fits best")
    # separated, even touching at one value, the likelihood has no maximum: the curve only grows steeper
    if x[y == 0].max() <= x[y == 1].min() or x[y == 1].max() <= x[y == 0].min():
        raise NoBestCurve("the similarities separate the pairs completely: no curve fits best")
    w = np.zeros(2)
    a = np.column_stack([x, np.ones_like(x)])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-a @ w))
        gradient = a.T @ (y - p)
        hessian = (a * (p * (1 - p))[:, None]).T @ a + 1e-9 * np.eye(2)
        step = np.linalg.solve(hessian, gradient)
        w += step
        if np.abs(step).max() < 1e-10:
            break
    return float(w[0]), float(w[1])


def scores(slope, intercept, x, y):
    """Log loss, Brier score and accuracy at 50% of the curve on X, Y."""
    p = np.clip(1 / (1 + np.exp(-(slope * x + intercept))), 1e-12, 1 - 1e-12)
    return (float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
            float(np.mean((p - y) ** 2)),
            float(np.mean((p >= 0.5) == (y == 1))))


def main():
    """Check LFW's archive and pairs.txt named on the command line, fit the
    curve on the pairs, report how it held on each fold, and write it as
    calibration.json."""
    parser = argparse.ArgumentParser(prog="calibrate.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lfw", required=True, help="LFW's archive of photos, lfw.tgz")
    parser.add_argument("--pairs", required=True, help="LFW's pairs.txt")
    parser.add_argument("--models", required=True, help="the folder of the engine's models")
    parser.add_argument("--out", required=True, help="where the fitted curve is written, calibration.json")
    args = parser.parse_args()
    with open(args.lfw, "rb") as lfw, open(args.pairs, "rb") as pairs:
        check_pinned(lfw, "lfw.tgz")
        check_pinned(pairs, "pairs.txt")
        folds = read_pairs(io.TextIOWrapper(pairs, encoding="utf-8"))
        with tempfile.TemporaryDirectory(prefix="calibrate-") as folder:
            try:
                return calibrate(unpack_photos(lfw, folder), folds, args.models, args.out)
            except NoBestCurve as e:
                sys.exit(f"calibrate.py: {e}")


def calibrate(photos, folds, models, out):
    """Fit the curve on LFW's FOLDS of pairs over the folder PHOTOS with the
    engine's MODELS, report how it held on each fold, and write it to OUT."""
    faces = facematch.Faces(models, 0.7)
    cache = {}

    def embedding(photo):
        """The main face's embedding in PHOTO, as the engine takes a master's,
        or None when none is found."""
        if photo not in cache:
            found = faces.embeddings(photo_path(photos, *photo))
            cache[photo] = facematch.main_face(found) if found else None
        return cache[photo]

    data, skipped = [], 0
    for k, fold in enumerate(folds):
        rows = []
        for a, b, same in fold:
            ea, eb = embedding(a), embedding(b)
            if ea is None or eb is None:
                skipped += 1
                continue
            rows.append((float(np.dot(ea, eb)), same))
        data.append(np.array(rows).reshape(-1, 2))
        print(f"fold {k + 1}: {len(rows)} pairs", file=sys.stderr, flush=True)
    held_out = []
    for k in range(len(data)):
        if not len(data[k]):
            continue  # every pair of the fold skipped: nothing to score on
        train = np.concatenate([d for i, d in enumerate(data) if i != k])
        slope, intercept = fit_logistic(train[:, 0], train[:, 1])
        held_out.append(scores(slope, intercept, data[k][:, 0], data[k][:, 1]))
    allrows = np.concatenate(data)
    slope, intercept = fit_logistic(allrows[:, 0], allrows[:, 1])
    loss, brier, accuracy = (np.mean([h[i] for h in held_out]) for i in range(3))
    spread = np.std([h[2] for h in held_out])
    # how the probabilities hold: the fraction of same-person pairs in bands of predicted probability
    p = 1 / (1 + np.exp(-(slope * allrows[:, 0] + intercept)))
    bands = []
    for low, high in [(0, .05), (.05, .2), (.2, .45), (.45, .55), (.55, .8), (.8, .95), (.95, 1.01)]:
        inside = (p >= low) & (p < high)
        if inside.any():
            bands.append({"predicted": [low, min(high, 1)], "pairs": int(inside.sum()),
                          "same_person": round(float(allrows[inside, 1].mean()), 4)})
    result = {"slope": slope, "intercept": intercept,
              "source": f"LFW, {len(allrows)} labelled pairs at even odds, {date.today().isoformat()}",
              "pairs": int(len(allrows)), "skipped": skipped,
              "held_out": {"log_loss": round(float(loss), 4), "brier": round(float(brier), 4),
                           "accuracy": round(float(accuracy), 4), "accuracy_spread": round(float(spread), 4)},
              "similarity_at_even_chance": round(-intercept / slope, 4) if slope else None,
              "bands": bands}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
