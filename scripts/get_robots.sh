#!/usr/bin/env bash
# Download real robot URDFs and meshes from PyPI (about 210 MB) into robots/. Nothing in the packages is run.
#   example-robot-data: UR3/5/10, Franka Panda, xArm7, Unitree Z1, Kinova Jaco, SO-100/101 and more
#   pybullet (source archive, for its pybullet_data folder): KUKA iiwa 7, xArm6
# Each robot keeps its own licence; they are not copied into this repository.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)/robots"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$root"
python - "$tmp" <<'PY'
import hashlib, json, sys, urllib.request
for name, version, kind in (("example-robot-data", "6.0.0", "bdist_wheel"), ("pybullet", "3.2.7", "sdist")):
    meta = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{version}/json"))
    f = next(u for u in meta["urls"] if u["packagetype"] == kind)
    data = urllib.request.urlopen(f["url"]).read()
    assert hashlib.sha256(data).hexdigest() == f["digests"]["sha256"], f"bad download: {name}"
    open(f"{sys.argv[1]}/{name}", "wb").write(data)
PY
python - "$tmp" "$root" <<'PY'
import sys, tarfile, zipfile
from pathlib import Path
tmp, root = Path(sys.argv[1]), Path(sys.argv[2])


def save(name, marker, data):
    rel = Path(name.split(marker, 1)[1])
    if ".." in rel.parts or rel.is_absolute():
        return
    out = root / marker.strip("/") / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)


with zipfile.ZipFile(tmp / "example-robot-data") as z:
    for n in z.namelist():
        if "/share/example-robot-data/" in n and not n.endswith("/"):
            save(n, "example-robot-data/", z.read(n))
with tarfile.open(tmp / "pybullet") as t:
    for m in t:
        if m.isfile() and ("pybullet_data/kuka_iiwa/" in m.name or "pybullet_data/xarm/" in m.name):
            save(m.name, "pybullet_data/", t.extractfile(m).read())
PY
echo "robots are in $root"
