# Changelog

## Unreleased

`calibrate.py` also scores its held-out crowds and templates as facematch
1.1.0 did, with the curve for one face whatever the masters and faces.
`calibration.json` carries those scores; its curves are unchanged. Against
1.1.0, templates of 2 to 5 masters bring the held-out log loss of a photo
of one face from 0.034-0.047 to 0.016-0.035, and of a photo of 30 faces
from 0.25-0.31 to 0.024-0.050.

## 1.2.0

The probability counts the faces in a candidate photo and the masters in
the template, so the numbers change for crowd photos and several masters
(hence 1.2.0). The curve was fitted for one face against one
face. The likeliest of many strangers is more alike than one stranger, so
crowd photos were given too high a probability: a similarity of 0.35 was
96.7% in a photo of 30 faces and is now 50.4%. A template averaged from
several masters is more alike to the person than one photo; templates of 2
to 5 masters now have curves of their own. calibration.json gains the
spreads of both kinds of similarity, the template curves and a held-out
check on crowds made of LFW faces; an older facematch reads it as before,
and facematch given an older one behaves as before. The curve for one face
is now engine 1.1.0's own, 0.0004 less steep.

`calibrate.py` pins LFW: it takes the archive `lfw.tgz` in place of an
unpacked folder, checks it and `pairs.txt` against SHA-256 sums before
reading anything, and unpacks the photos into a temporary folder. LFW's
site is gone; the README names the figshare copies.

Both engines were calibrated again on the pinned files. 1.0.0 gives the
shipped curve and scores to the last digit, so the files are the ones the
calibration of 2026-10-11 used. 1.1.0 is as accurate: 98.83% right at 50%
on held-out folds, log loss 0.0454, Brier score 0.0098, the same pairs in
each band, the curve's slope 0.0004 lower. `calibration.json` stays.

Tests, run in the build container by `./build-appimage.sh --test` and by the
release workflow before it builds. They pin the command-line options and the
text and JSON reports, which the Tuatara package relies on.

Photos are read only when they are JPEG, PNG, WebP or BMP; anything else
is refused with a warning. OpenCV carries decoders for many more formats
(TIFF, JPEG 2000, HDR and others), each of them code an untrusted photo
reaches. A missing file now says "no such file".

A label now always belongs to the percentage shown: 94.96% was printed as
"95.0% Very likely", where the scale says "Almost certain". Candidates held
at 99% or 1% are ranked by their similarity instead of the order given. A
photo named twice is compared once; one photo given twice as master no
longer reports that it agrees with itself. A face the recogniser cannot
measure is reported, not given "Almost no chance" and NaN in the JSON.
facematch.py turns off a library's update check itself, so a run from
source stays offline too. Inside another AppImage it no longer looks for
its models in that AppImage.

`calibrate.py` reads LFW's files from the same open file it checked, leaves
out a fold whose pairs were all skipped instead of crashing, and stops when
the similarities separate the pairs completely.

`build-appimage.sh` makes its container again when the one it finds was
made for the project in another folder, which could no longer start, or
for another Python or image; it mounts the download cache read-only, does
not keep a container whose setup failed, refuses an unknown option, and
has a `--calibrate` mode. The README's calibration steps did not work as
written; they now use that mode.

## 1.1.0

The stack under the engine moved to current versions: Python 3.12.7 to
3.14.10, numpy 1.26.4 (no longer supported) to 2.5.4, ONNX Runtime 1.19.2
to 1.31.1, OpenCV 4.10 to 4.14 and Pillow 12.3 to 13.0, with the packages
they need; coloredlogs, humanfriendly, sympy and mpmath are no longer in it.
Pillow 13.0 fixes 41 advisories, among them overflows in decoders of photo
formats that the engine opens. InsightFace stays 0.7.3.

The calibration of 2026-10-11 still holds. On 54 test photos the faces and
landmarks found are the same, every similarity is within 0.0005 of 1.0.0's
and every probability within 0.2 points; rankings change only between
photos less than 0.0003 apart. The small change comes from the face
alignment, where numpy 2 rounds in another order; ONNX Runtime gives the
same embeddings for the same aligned face.

## 1.0.0

First release as a project of its own; before, it was the engine in the
facematch package of tuatara-packages.

Faces found by YuNet 2023mar, aligned with InsightFace's `norm_crop` and
compared by AuraFace-v1, each candidate given the probability that it shows
the person of the master photos, from the logistic curve fitted on LFW on
2026-10-11, with the ODNI's words for it. One AppImage, built from pinned
downloads: files by SHA-256, the models by commit, the Python packages by the
hashes in `requirements.txt`. `--version` is new.
