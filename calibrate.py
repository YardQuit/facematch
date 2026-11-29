#!/usr/bin/env python3
# calibrate.py --- Fit how a similarity becomes a probability, on LFW's labelled pairs.
# Copyright (C) 2026 Michael A Jones.  GPL-3.0-or-later; see LICENSE.

"""Fit how a similarity becomes a probability, on LFW's labelled pairs.

Runs facematch's own pipeline (YuNet, norm_crop, AuraFace) over LFW's
standard protocol, pairs.txt: ten folds of 300 pairs of one person and 300
of two. For each fold a logistic curve P(same | similarity) is fitted on the
other nine and scored on it (log loss, Brier score, accuracy at 50%), so the
report says how well the probabilities hold on photos the curve never saw;
then the curve fitted on all 6000 is written as calibration.json, with how
the similarities of each kind of pair are spread (their quantiles). The
pairs are half the same person, so the probabilities are at even odds.

A template of several masters is more alike to the person than one photo,
so curves for 2 to 5 masters are fitted the same way on LFW's people with
enough photos: each person's photos averaged as facematch averages masters,
compared with another photo of theirs and with a stranger's, the folds split
by person. Last, crowds made of LFW faces check, on folds the curves never
saw, the probability facematch gives the likeliest of several faces.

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
import os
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


# The template sizes calibrated; facematch uses the largest not above its masters.
TEMPLATE_SIZES = (2, 3, 4, 5)
# The numbers of faces in the crowds checked.
CROWD_SIZES = (1, 2, 5, 10, 30)
# Trials taken from one person, so that LFW's most photographed people do not outweigh the rest.
PER_PERSON = 5
SEED = 1


def quantiles(values):
    """201 evenly spaced quantiles of VALUES, from the least to the greatest."""
    return [round(float(q), 5) for q in np.quantile(values, np.linspace(0.0, 1.0, 201))]


def fit_folds(data):
    """The curve fitted on DATA, a list of folds, each an array of rows
    (similarity, same): fitted on all but one fold and scored on that one,
    each fold in turn, then fitted on all; a dict ready for JSON, with the
    quantiles of the similarities of each kind of pair."""
    held_out = []
    for k in range(len(data)):
        if not len(data[k]):
            continue  # every pair of the fold skipped: nothing to score on
        train = np.concatenate([d for i, d in enumerate(data) if i != k])
        slope, intercept = fit_logistic(train[:, 0], train[:, 1])
        held_out.append(scores(slope, intercept, data[k][:, 0], data[k][:, 1]))
    rows = np.concatenate(data)
    slope, intercept = fit_logistic(rows[:, 0], rows[:, 1])
    loss, brier, accuracy = (np.mean([h[i] for h in held_out]) for i in range(3))
    return {"slope": slope, "intercept": intercept, "pairs": int(len(rows)),
            "held_out": {"log_loss": round(float(loss), 4), "brier": round(float(brier), 4),
                         "accuracy": round(float(accuracy), 4),
                         "accuracy_spread": round(float(np.std([h[2] for h in held_out])), 4)},
            "same": quantiles(rows[rows[:, 1] == 1, 0]), "different": quantiles(rows[rows[:, 1] == 0, 0])}


def bands(entry, rows):
    """How the probabilities of ENTRY's curve hold on ROWS (similarity, same):
    the share of same-person pairs in bands of predicted probability."""
    p = 1 / (1 + np.exp(-(entry["slope"] * rows[:, 0] + entry["intercept"])))
    found = []
    for low, high in [(0, .05), (.05, .2), (.2, .45), (.45, .55), (.55, .8), (.8, .95), (.95, 1.01)]:
        inside = (p >= low) & (p < high)
        if inside.any():
            found.append({"predicted": [low, min(high, 1)], "pairs": int(inside.sum()),
                          "same_person": round(float(rows[inside, 1].mean()), 4)})
    return found


def people_of(photos):
    """LFW's people under the folder PHOTOS: a dict of each name to the
    numbers of their photos, in order."""
    people = {}
    for name in sorted(os.listdir(photos)):
        folder = os.path.join(photos, name)
        if os.path.isdir(folder):
            people[name] = sorted(int(f[len(name) + 1:-4]) for f in os.listdir(folder)
                                  if f.startswith(name + "_") and f.endswith(".jpg"))
    return people


def fold_of(name):
    """The fold, 0 to 9, of the person NAME: the same on every run."""
    return int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) % 10


def trials(people, masters, rng):
    """For each person of PEOPLE with more than MASTERS photos, up to
    PER_PERSON trials (fold, template, probe, stranger): MASTERS of their
    photos, another of theirs, and a photo of someone else of their fold."""
    folds = [[(n, k) for n in people if fold_of(n) == f for k in people[n]] for f in range(10)]
    found = []
    for name, numbers in people.items():
        if len(numbers) <= masters:
            continue
        pool = [p for p in folds[fold_of(name)] if p[0] != name]
        for _ in range(min(PER_PERSON, len(numbers) - masters)):
            chosen = rng.choice(numbers, masters + 1, replace=False)
            if not pool:
                break
            stranger = pool[rng.integers(len(pool))]
            found.append((fold_of(name), [(name, int(k)) for k in chosen[:-1]], (name, int(chosen[-1])), stranger))
    return found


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

    def template(photos_of):
        """The template of the photos PHOTOS_OF as facematch makes it, or None
        when a photo has no face or they cancel out."""
        found = [embedding(p) for p in photos_of]
        return None if any(e is None for e in found) else facematch.average(found)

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
    single = fit_folds(data)
    even = round(-single["intercept"] / single["slope"], 4) if single["slope"] else None
    result = {"slope": single["slope"], "intercept": single["intercept"],
              "source": f"LFW, {single['pairs']} labelled pairs at even odds, {date.today().isoformat()}",
              "pairs": single["pairs"], "skipped": skipped, "held_out": single["held_out"],
              "similarity_at_even_chance": even,
              "bands": bands(single, np.concatenate(data)), "same": single["same"], "different": single["different"],
              "templates": [], "crowds": []}

    people = people_of(photos)
    for masters in (1,) + TEMPLATE_SIZES:
        rng = np.random.default_rng(SEED + masters)
        made = []  # (fold, template, probe embedding, similarity to the probe, similarity to the stranger)
        for fold, chosen, probe, stranger in trials(people, masters, rng):
            mean, ep, es = template(chosen), embedding(probe), embedding(stranger)
            if mean is not None and ep is not None and es is not None:
                made.append((fold, chosen, mean, float(np.dot(mean, ep)), float(np.dot(mean, es))))
        folded = [np.array([(m[3], 1) for m in made if m[0] == f] + [(m[4], 0) for m in made if m[0] == f])
                  .reshape(-1, 2) for f in range(10)]
        if sum(len(d) > 0 for d in folded) < 2:
            print(f"templates of {masters}: too few people with enough photos, left out", file=sys.stderr)
            continue
        if masters > 1:
            result["templates"].append({"masters": masters, **fit_folds(folded)})
        result["crowds"] += crowds(masters, made, folded, people, embedding, rng, single)
        print(f"templates of {masters}: {len(made)} trials", file=sys.stderr, flush=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    return 0


def crowds(masters, made, folded, people, embedding, rng, single):
    """How the probability of the likeliest of several faces holds, for
    templates of MASTERS photos: for each fold, the curve and the spreads
    fitted on the other folds of FOLDED, and crowds of each size in
    CROWD_SIZES made from the trials MADE of that fold (fold, template photos,
    template, similarity to the probe, -), half with the person's probe among
    strangers of the fold. Scored as facematch gives it, as the curve for
    one face would, and as facematch 1.1.0 did: SINGLE's curve for one face
    against one face, whatever the masters and faces; a list of dicts ready
    for JSON."""
    ways = ("as_in_1_1_0", "as_one_face", "counting_faces")
    old = {"slope": single["slope"], "intercept": single["intercept"]}
    totals = {(n, way): [] for n in CROWD_SIZES for way in ways}
    for k in range(10):
        trials_k = [m for m in made if m[0] == k]
        if not trials_k:
            continue
        entry = fit_folds([d for i, d in enumerate(folded) if i != k])
        pool = [(n, p) for n in people if fold_of(n) == k for p in people[n]]
        for i, (_, chosen, mean, to_probe, _) in enumerate(trials_k):
            person = chosen[0][0]
            strangers = [p for p in pool if p[0] != person]
            present = i % 2 == 0
            for n in CROWD_SIZES:
                count = n - 1 if present else n
                picked = [strangers[j] for j in rng.choice(len(strangers), min(count, len(strangers)), replace=False)]
                found = [float(np.dot(mean, e)) for e in map(embedding, picked) if e is not None]
                if present:
                    found.append(to_probe)
                if not found:
                    continue
                best = max(found)
                for way, curve, faces in (("as_in_1_1_0", old, 1), ("as_one_face", entry, 1),
                                          ("counting_faces", entry, len(found))):
                    p = facematch.probability(best, curve, faces=faces)
                    p = min(max(p, 1e-12), 1 - 1e-12)
                    totals[(n, way)].append((p, 1.0 if present else 0.0))
    found = []
    for n in CROWD_SIZES:
        entry = {"masters": masters, "faces": n, "trials": len(totals[(n, "counting_faces")])}
        if not entry["trials"]:
            continue
        for way in ways:
            p, y = np.array(totals[(n, way)]).T
            entry[way] = {"log_loss": round(float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), 4),
                          "brier": round(float(np.mean((p - y) ** 2)), 4)}
        found.append(entry)
    return found


if __name__ == "__main__":
    sys.exit(main())
