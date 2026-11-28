#!/usr/bin/env bash
# Copyright (C) 2026 Michael A Jones.  GPL-3.0-or-later; see LICENSE.
# Make build/facematch-x86_64.AppImage, the facematch engine with all it
# needs in one file that installs nothing: a relocatable Python
# (python-build-standalone), InsightFace with its dependencies, ONNX Runtime
# and OpenCV, the models (YuNet from OpenCV Zoo, MIT; AuraFace-v1's
# glintr100.onnx from fal, Apache 2.0) with their licences, and
# calibration.json. Built in an Ubuntu 24.04 podman container, so that it
# runs where glibc is 2.39 or later.
#
# Every download is pinned: the files by their SHA-256, the models by the
# commit of the repository they come from as well, the Python packages by
# the hashes in requirements.txt. A download that is not the file expected
# is not used. What is downloaded is kept in build/cache/ for the next
# build, which the container may only read; the container is named after
# requirements.txt, the Python and the image, so a change to any of them is
# built in a new one.
#
# Usage: ./build-appimage.sh            the AppImage (calibration.json must exist)
#        ./build-appimage.sh --env      only the container's Python with its
#                                       packages and the models, left running
#        ./build-appimage.sh --test     the tests (tests/) run by that Python;
#                                       with FACEMATCH_LFW naming the pinned
#                                       lfw.tgz, also those comparing real faces
#        ./build-appimage.sh --calibrate LFW.TGZ PAIRS.TXT
#                                       calibrate.py run by that Python on LFW,
#                                       its curve written to build/calibration.json
set -euo pipefail
usage() { sed -n '/^# Usage:/,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//' >&2; exit 2; }
mode="${1:-}"
case "$mode" in
  ""|--env|--test) [ $# -le 1 ] || usage ;;
  --calibrate) [ $# -eq 3 ] || usage ;;
  *) usage ;;
esac
here="$(cd "$(dirname "$0")" && pwd)"
build="$here/build"
cache="$build/cache"
mkdir -p "$cache/models"
image=docker.io/library/ubuntu:24.04@sha256:68ee22004a9109b44973313b02ff7b1de250f1de0f5ecb628d73f579aaff33ac

python_url=https://github.com/astral-sh/python-build-standalone/releases/download/20261026/cpython-3.14.10+20261026-x86_64-unknown-linux-gnu-install_only.tar.gz
python_sha256=1b38024924eb7f4cf0cab45d7b871d1f1991354190fccd2625ac7529a43786e2

# "cache-ro": containers made before the cache was mounted read-only could write to it
container="facematch-build-$( (cat "$here/requirements.txt"; echo "$python_sha256 $image cache-ro") |
  sha256sum | cut -c1-12)"

yunet_commit=48b10fa505aeb51fbd127fc60a5c660040e823b7
yunet_url=https://github.com/opencv/opencv_zoo/raw/$yunet_commit/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
yunet_sha256=8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4
yunet_licence_url=https://raw.githubusercontent.com/opencv/opencv_zoo/$yunet_commit/models/face_detection_yunet/LICENSE
yunet_licence_sha256=c83b8120c50ccbd4c4f96edf53141bdd566ebb8f8e9227e415326aa1b1aba958
auraface=https://huggingface.co/fal/AuraFace-v1/resolve/af6d057c9b0ec4071d4c49c80e3539258798b609
auraface_sha256=a7933ea5330113b01c9b60351d8f4c33003f145d8470ac5f0e52ee2effe25c60
auraface_licence_sha256=609e2cb599f84aaa41d8ef29d8fdb04d164fab22e8d9292ca34a599d0f56a338
appimagetool_url=https://github.com/AppImage/appimagetool/releases/download/1.9.1/appimagetool-x86_64.AppImage
appimagetool_sha256=ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0
runtime_url=https://github.com/AppImage/type2-runtime/releases/download/20251108/runtime-x86_64
runtime_sha256=2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d

verify() {  # stop unless the file $1 has the SHA-256 $2
  echo "$2  $1" | sha256sum -c --status || { echo "$1 changed since it was checked: not used" >&2; exit 1; }
}
fetch() {  # download $1 to $2 unless it is there with SHA-256 $3; a download that differs is not kept
  if ! echo "$3  $2" | sha256sum -c --status 2>/dev/null; then
    curl -sSfL -o "$2.part" "$1"
    if ! echo "$3  $2.part" | sha256sum -c --status; then
      rm -f "$2.part"
      echo "$1 is not the file expected: not used" >&2
      exit 1
    fi
    mv "$2.part" "$2"
  fi
}
fetch "$python_url" "$cache/python.tar.gz" "$python_sha256"
fetch "$yunet_url" "$cache/models/face_detection_yunet_2023mar.onnx" "$yunet_sha256"
fetch "$yunet_licence_url" "$cache/models/LICENSE-YuNet" "$yunet_licence_sha256"
fetch "$auraface/glintr100.onnx" "$cache/models/glintr100.onnx" "$auraface_sha256"
fetch "$auraface/LICENSE.md" "$cache/models/LICENSE-AuraFace.md" "$auraface_licence_sha256"
fetch "$appimagetool_url" "$cache/appimagetool-x86_64.AppImage" "$appimagetool_sha256"
fetch "$runtime_url" "$cache/runtime-x86_64" "$runtime_sha256"
chmod +x "$cache/appimagetool-x86_64.AppImage"

# a container made before the project moved holds a cache folder that is gone: made again
if podman container exists "$container"; then
  mounted=$(podman inspect -f '{{range .Mounts}}{{if eq .Destination "/cache"}}{{.Source}}{{end}}{{end}}' "$container")
  [ "$(readlink -f "$mounted")" = "$(readlink -f "$cache")" ] || podman rm -f "$container" >/dev/null
fi
# stopped when the build ends, however it ends; --env leaves it running
[ "$mode" = --env ] || trap 'podman stop -t 0 "$container" >/dev/null 2>&1 || true' EXIT
if ! podman container exists "$container"; then
  podman run -d --name "$container" -v "$cache:/cache:ro,z" "$image" sleep infinity >/dev/null
  # a container whose setup failed is not kept, or the next build would take it as ready
  podman exec "$container" sh -c 'DEBIAN_FRONTEND=noninteractive apt-get update -qq &&
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential >/dev/null' ||
    { podman rm -f "$container" >/dev/null; exit 1; }
fi
podman start "$container" >/dev/null
others=$(podman ps -a --format '{{.Names}}' | grep '^facematch-build-' | grep -vx "$container" || true)
[ -z "$others" ] || echo "containers of earlier builds, no longer used: $(echo $others)" >&2
podman cp "$here/requirements.txt" "$container:/tmp/requirements.txt"
# the Python and its packages, made once: InsightFace builds its C parts here
podman exec "$container" bash -c '
  set -e
  if [ ! -x /opt/AppDir/usr/python/bin/python3 ]; then
    # unpacked aside and moved in whole, so that a broken unpacking is never taken as done
    rm -rf /opt/python.part && mkdir -p /opt/python.part /opt/AppDir/usr
    tar -xzf /cache/python.tar.gz -C /opt/python.part
    rm -rf /opt/AppDir/usr/python && mv /opt/python.part/python /opt/AppDir/usr/python
  fi
  py=/opt/AppDir/usr/python/bin/python3
  export NO_ALBUMENTATIONS_UPDATE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
  install="$py -m pip install -q --no-cache-dir --require-hashes --no-deps"
  if ! $py -c "import insightface" 2>/dev/null; then
    # every package but InsightFace first, among them what it is built with; each package
    # in requirements.txt starts a line with its name, its hashes on the lines below
    req=/tmp/requirements.txt
    awk "/^insightface==/ {skip=1; next} /^[^ ]/ {skip=0} !skip" $req > /tmp/without-insightface.txt
    awk "/^insightface==/ {take=1; print; next} /^[^ ]/ {take=0} take" $req > /tmp/insightface.txt
    $install -r /tmp/without-insightface.txt
    # InsightFace compiled with the system compiler, against the numpy just installed
    CC=gcc CXX=g++ $install --no-build-isolation -r /tmp/insightface.txt
  fi
  $py -m pip check
  $py -c "import insightface, onnxruntime, cv2, numpy"'
if [ "$mode" = --env ]; then
  echo "the engine Python is ready in the container $container, at /opt/AppDir/usr/python"
  exit 0
fi

# -E -s and not -I, which would also leave out the script's folder, where calibrate.py finds facematch.py
run() {  # run the container's Python in /engine-run with the arguments given
  podman exec -w /engine-run -e NO_ALBUMENTATIONS_UPDATE=1 -e FACEMATCH_MODELS=/engine-run/models \
    -e FACEMATCH_LFW="${lfw:-}" "$container" \
    /opt/AppDir/usr/python/bin/python3 -E -s -B -W ignore::FutureWarning "$@"
}
fresh() {  # an empty /engine-run in the container, facematch.py and calibrate.py copied in
  podman exec "$container" rm -rf /engine-run
  podman exec "$container" mkdir -p /engine-run/models
  podman cp "$here/facematch.py" "$container:/engine-run/facematch.py"
  podman cp "$here/calibrate.py" "$container:/engine-run/calibrate.py"
}

if [ "$mode" = --calibrate ]; then
  fresh
  podman cp "$2" "$container:/engine-run/lfw.tgz"
  podman cp "$3" "$container:/engine-run/pairs.txt"
  run calibrate.py --lfw lfw.tgz --pairs pairs.txt --models /cache/models --out calibration.json
  podman cp "$container:/engine-run/calibration.json" "$build/calibration.json"
  echo "$build/calibration.json: compare it with calibration.json before taking it" >&2
  exit
fi

[ -s "$here/calibration.json" ] || { echo "no calibration.json: run --calibrate first (see README.md)" >&2; exit 1; }

if [ "$mode" = --test ]; then
  # copied in afresh, as the build does; the models linked from the cache beside calibration.json
  fresh
  podman cp "$here/tests" "$container:/engine-run/tests"
  podman cp "$here/calibration.json" "$container:/engine-run/models/calibration.json"
  podman exec "$container" sh -c 'ln -s /cache/models/*.onnx /engine-run/models/'
  if [ -n "${FACEMATCH_LFW:-}" ]; then
    podman cp "$FACEMATCH_LFW" "$container:/engine-run/lfw.tgz"
    lfw=/engine-run/lfw.tgz
  fi
  run -m unittest discover -s tests -t . -v
  exit
fi
# the engine copied in afresh each build, never read through a mount
podman exec "$container" rm -rf /engine-now
podman exec "$container" mkdir /engine-now
podman cp "$here/facematch.py" "$container:/engine-now/facematch.py"
podman cp "$here/calibration.json" "$container:/engine-now/calibration.json"
podman exec "$container" bash -c '
  set -e
  app=/opt/AppDir
  mkdir -p $app/usr/share/facematch/models $app/usr/share/facematch/licenses
  cp /engine-now/facematch.py $app/usr/share/facematch/
  cp /engine-now/calibration.json /cache/models/face_detection_yunet_2023mar.onnx /cache/models/glintr100.onnx \
    $app/usr/share/facematch/models/
  cp /cache/models/LICENSE-YuNet /cache/models/LICENSE-AuraFace.md $app/usr/share/facematch/licenses/
  cat > $app/AppRun <<"EOF"
#!/bin/sh
here="$(dirname "$(readlink -f "$0")")"
export APPDIR="$here" NO_ALBUMENTATIONS_UPDATE=1 OMP_NUM_THREADS=4 MALLOC_ARENA_MAX=2
exec "$here/usr/python/bin/python3" -I -s -W ignore::FutureWarning "$here/usr/share/facematch/facematch.py" "$@"
EOF
  chmod +x $app/AppRun
  printf "[Desktop Entry]\nType=Application\nName=facematch\nExec=facematch\nIcon=facematch\nTerminal=true\n%s\n" \
    "Categories=Utility;" > $app/facematch.desktop
  rm -rf /tmp/AppDir && cp -a $app /tmp/AppDir'
rm -rf "$build/AppDir"
podman cp "$container:/tmp/AppDir" "$build/AppDir"
# what comes out of the container is not trusted: a link in it pointing out of it
# could send a write below, or a file packed into the AppImage, anywhere on this machine
appdir="$(readlink -f "$build/AppDir")"
while IFS= read -r -d '' link; do
  case "$(readlink -m "$link")" in
    "$appdir"/*) ;;
    *) echo "$link points out of the AppDir: not built" >&2; exit 1 ;;
  esac
done < <(find "$appdir" -type l -print0)
cp --remove-destination "$here/LICENSE" "$build/AppDir/usr/share/facematch/licenses/LICENSE-facematch"
cp --remove-destination "$here/facematch.png" "$build/AppDir/facematch.png"
verify "$cache/appimagetool-x86_64.AppImage" "$appimagetool_sha256"
verify "$cache/runtime-x86_64" "$runtime_sha256"
ARCH=x86_64 "$cache/appimagetool-x86_64.AppImage" --appimage-extract-and-run --no-appstream \
  --runtime-file "$cache/runtime-x86_64" "$build/AppDir" "$build/facematch-x86_64.AppImage" >/dev/null
echo "$build/facematch-x86_64.AppImage"
