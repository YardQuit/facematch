# Changelog

## Unreleased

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

`build-appimage.sh` makes its container again when the one it finds was
made for the project in another folder, which could no longer start.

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
