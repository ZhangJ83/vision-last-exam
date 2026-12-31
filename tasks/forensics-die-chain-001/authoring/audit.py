"""Run offline. Optionally pass the folder of original JPEGs to replay every crop."""

import hashlib
import json
from pathlib import Path
import sys
from collections import Counter

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
cv.setNumThreads(1)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def replay(raw, spec):
    src = cv.imread(str(raw), cv.IMREAD_GRAYSCALE)
    size = spec["width"]
    center = np.asarray(spec["center_xy"])
    M = cv.getRotationMatrix2D(tuple(center), spec["ccw_degrees"], 1)
    M[:, 2] += (size - 1) / 2 - center
    rotated = cv.warpAffine(src, M, (size, size), flags=cv.INTER_CUBIC)
    crop = cv.resize(rotated, (464, 464), interpolation=cv.INTER_AREA)
    yy, xx = np.mgrid[:464, :464] - 231.5
    inside = xx**2 + yy**2 < 230**2
    lo, hi = np.percentile(crop[inside], [0.2, 99.8])
    assert np.allclose([lo, hi], [spec["low"], spec["high"]])
    pixels = np.clip(
        np.rint(1 + 253 * (crop.astype(float) - lo) / (hi - lo)), 1, 254
    ).astype("uint8")
    pixels[~inside] = 0
    return pixels


def main():
    provenance = json.loads(
        Path(__file__).with_name("provenance.json").read_text("utf8")
    )
    rows = provenance["upstream_sources"]
    assets = ROOT / "environment/assets"
    assert set(rows) == {"q"} | {f"c{i:02}" for i in range(1, 41)}
    assert len({r["uri"] for r in rows.values()}) == 41
    assert len({r["rrdp_row_id"] for r in rows.values()}) == 41
    truth = {}
    for side in ("obverse_die", "reverse_die"):
        counts = Counter(r[side] for r in rows.values())
        assert sorted(counts.values()) == [1] * 39 + [2]
        matches = [
            k for k, r in rows.items() if k != "q" and r[side] == rows["q"][side]
        ]
        assert len(matches) == 1
        truth[side + "_mate"] = matches[0]
    assert len(set(truth.values())) == 2
    assert truth == json.loads((ROOT / "tests/expected.json").read_text())
    assert len(list(assets.iterdir())) == 82
    for key, row in rows.items():
        for side in ("obv", "rev"):
            spec = row["photos"][side]
            p = assets / f"{key}_{side}.png"
            assert digest(p) == spec["output_sha256"]
            buf = p.read_bytes()
            assert len(buf) == 216170 and buf[24:26] == bytes([8, 0])
            pos = 8
            kinds = []
            while pos < len(buf):
                kinds.append(buf[pos + 4 : pos + 8])
                pos += 12 + int.from_bytes(buf[pos : pos + 4], "big")
            assert pos == len(buf) and set(kinds) == {b"IHDR", b"IDAT", b"IEND"}
            x = cv.imread(str(p), 0)
            assert x.shape == (464, 464)
            if len(sys.argv) > 1:
                raw = Path(sys.argv[1]) / spec["url"].split("/")[-1]
                assert digest(raw) == provenance["raw_sha256"][raw.name]
                assert np.array_equal(replay(raw, spec), x), p
    print(
        "41 distinct objects, 80 distinct dies, 82 metadata-free grayscale PNGs verified"
    )
    if len(sys.argv) > 1:
        print("All 82 source photographs reproduced the distributed pixels.")


if __name__ == "__main__":
    main()
