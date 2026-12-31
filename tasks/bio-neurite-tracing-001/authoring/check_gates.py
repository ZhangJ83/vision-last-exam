"""Run from any directory with python -B. Optionally pass the two source TIFFs."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "authoring"
ASSETS = ROOT / "environment/assets"
TESTS = ROOT / "tests"
prov = json.loads((PRIVATE/"provenance.json").read_bytes())
names = [f"s_{i:02}.png" for i in range(24)]
assert sorted(f.name for f in ASSETS.iterdir()) == names
assert sorted(prov["asset_sha256"]) == names
size = 0
for name in names:
    data = (ASSETS/name).read_bytes()
    assert hashlib.sha256(data).hexdigest() == prov["asset_sha256"][name]
    size += len(data)
    assert data[24:26] == bytes([8, 0])
    parts = []
    pos = 8
    while pos < len(data):
        length, kind = struct.unpack_from(">I4s", data, pos)
        parts.append(kind)
        pos += 12 + length
    assert pos == len(data) and parts[0] == b"IHDR" and parts[-1] == b"IEND"
    assert set(parts[1:-1]) == {b"IDAT"}
    with Image.open(ASSETS/name) as im:
        assert im.size == (992, 992) and im.mode == "L" and not im.info
        im.verify()
assert size <= 20*1024**2
total = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
assert total <= 25*1024**2
print(size, "bytes of grayscale PNGs, critical chunks only.", total, "task bytes")
mask = np.array(Image.open(TESTS/"gt_mask.png"))
assert set(np.unique(mask)) == {0, 255}
assert ndi.label(mask)[1] == 1 and 150 <= np.count_nonzero(mask) < mask.size/200
expected = json.loads((TESTS/"expected.json").read_bytes())
assert expected == {"end_xy": np.rint(ndi.center_of_mass(mask)[::-1]).astype(int).tolist()}

if len(sys.argv) > 1:
    raw, seg = map(Path, sys.argv[1:])
    for path, key in [(raw, "image/train-input.tif"), (seg, "seg/train-labels.tif")]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == prov["raw_sha256"][key]
    with Image.open(raw) as img, Image.open(seg) as gt:
        assert img.n_frames == gt.n_frames == 100
        planes = []
        for j, name in enumerate(names):
            img.seek(31+j)
            gt.seek(31+j)
            # Undo orientation using the explicit coordinate relation.
            source = np.array(img)
            target = np.array(gt) == 9
            y, x = np.indices(mask.shape)
            assert np.array_equal(source[1007-y, 1007-x], np.array(Image.open(ASSETS/name)))
            plane = target[1007-y, 1007-x]
            assert plane.sum() == target.sum()
            assert ndi.label(plane)[1] == (2 if j == 1 or 4 <= j <= 17 else 1)
            planes.append(plane)
        assert planes[0][644, 458]
        assert np.array_equal(planes[-1], mask == 255)
        assert ndi.label(planes, np.ones((3,3,3)))[1] == 1
        assert min(np.count_nonzero(a & b) for a,b in zip(planes, planes[1:])) >= 157
        # Independent forward traversal of the intact label, including
        # movement within each slice. There is no backward step in z.
        reachable = np.zeros_like(planes[0])
        reachable[644, 458] = True
        for plane in planes:
            interior = ndi.distance_transform_edt(plane) > 3.5
            reachable = ndi.binary_propagation(reachable & interior, mask=interior)
            assert reachable.any()
        assert reachable[expected["end_xy"][1], expected["end_xy"][0]]
        print("All pixels, the anchor, connectivity and exact mask verified against both TIFFs.")

good = json.dumps(expected)
x,y = expected["end_xy"]
bad = [None, "", " ", b"\xff", "{", "null", "[]", "{}", "false", good+good,
       good[:-1]+', "other": 0}', good[:-1]+', "end_xy": null}',
       '{"end_xy":null,'+good[1:], good[:-1]+', " end_xy": 1}',
       good.replace("end_xy", " end_xy "), good[:-1]+', "end_\\u0078y": 1}']
bad += [good.replace(str(x), t) for t in ["null","NaN","Infinity","-Infinity","false",
        "true",f'"{x}"',str(x)+".0",str(x)+"e0","-1","992","9"*6000]]
bad += [json.dumps({"end_xy": value}) for value in
        [x, None, [x], [x,y,0], [x,992], [x,-1], [x,True], [x,str(y)], [x,float(y)], [458,644]]]
with tempfile.TemporaryDirectory() as tmp:
    base = Path(tmp)
    def probe(value, target):
        if value is not None:
            (base/"answer.json").write_bytes(value if isinstance(value,bytes) else value.encode())
        subprocess.run([sys.executable,"-B",str(TESTS/"evaluate.py")], check=True,
                       env=dict(os.environ,VLE_WORKSPACE_DIR=tmp,VLE_LOG_DIR=tmp), timeout=15)
        assert (base/"reward.txt").read_text().strip() == str(target)
        assert json.loads((base/"report.json").read_bytes()) == {"reward":target}
    for invalid in bad:
        probe(invalid,0)
    probe(good,1)
    for edge, value in [(mask.astype(bool) ^ ndi.binary_erosion(mask),1),
                        (ndi.binary_dilation(mask) ^ mask.astype(bool),0)]:
        for row,col in np.argwhere(edge)[np.linspace(0,edge.sum()-1,6,dtype=int)]:
            probe(json.dumps({"end_xy":[int(col),int(row)]}),value)
    print(len(bad), "negative probes, centroid and 12 boundary probes passed.")
