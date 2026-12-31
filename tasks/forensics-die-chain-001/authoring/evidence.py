"""Render the registered comparison plate from distributed PNGs and solver poses."""

from pathlib import Path
import cv2 as cv
import numpy as np
import json

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "environment/assets"
stats = json.loads((HERE / "rankings.json").read_text())
paper = np.full((1090, 1400, 3), (246, 246, 242), np.uint8)
ink = (39, 39, 28)
teal = (109, 106, 0)
rust = (30, 73, 180)


def label(text, x, y, size=0.65, color=ink, thickness=1):
    cv.putText(
        paper, text, (x, y), cv.FONT_HERSHEY_SIMPLEX, size, color, thickness, cv.LINE_AA
    )


def panel(side, y, box, points):
    records = stats[side][:2]
    names = ["q", records[0]["id"], records[1]["id"]]
    for i, k in enumerate(names):
        x = 34 + 450 * i
        g = cv.imread(str(DATA / f"{k}_{side}.png"), 0)
        if i:
            rec = records[i - 1]
            ang, sc, tx, ty = rec["pose"]
            M = cv.getRotationMatrix2D((231.5, 231.5), ang, sc)
            M[:, 2] += np.array([tx, ty]) * 464 / 96
            g = cv.warpAffine(g, M, g.shape)
        left, top, w, h = box
        cut = g[top : top + h, left : left + w]
        out = cv.cvtColor(
            cv.resize(cut, (432, 336), interpolation=cv.INTER_CUBIC), cv.COLOR_GRAY2BGR
        )
        for num, (a, b) in enumerate(points, 1):
            col = (60, 222, 255)
            u, v = round((a - left) * 432 / w), round((b - top) * 336 / h)
            for c, t in [((25, 25, 25), 3), (col, 1)]:
                cv.circle(out, (u, v), 32, c, t, cv.LINE_AA)
                cv.putText(out, str(num), (u - 34, v - 25), 0, 0.55, c, t, cv.LINE_AA)
        paper[y : y + 336, x : x + 432] = out
        name = ["Query", "RRDP mate", "Runner-up"][i] + "   " + k
        if i:
            name += f"     {records[i-1]['score']:.3f}"
        label(name, x, y - 15, 0.68, [ink, teal, rust][i], 2)


label("One denarius, two die links", 34, 50, 1.15, ink, 2)
label(
    "Each row uses the same query coordinates. Circles mark corresponding regions for inspection.",
    35,
    86,
    0.72,
)
label(
    "OBVERSE     1  Paired curls below the lock       2  Lower eyelid       3  Base of the nose",
    35,
    137,
    0.75,
    teal,
    2,
)
panel("obv", 195, (24, 58, 423, 329), [(139, 319), (311, 191), (386, 285)])
label(
    "REVERSE     1  Hoof outline       2  Inner angle of one leg       3  Other hock",
    35,
    590,
    0.75,
    teal,
    2,
)
panel("rev", 648, (25, 63, 405, 315), [(254, 154), (183, 242), (278, 309)])
label(
    "Physical details vary with wear and lighting. The score sums four channel similarities over the overlap.",
    35,
    1035,
    0.68,
)
label(
    "RRC 361/1c     |     National Numismatic Collection, De Nederlandsche Bank     /     American Numismatic Society",
    35,
    1068,
    0.62,
)
cv.imwrite(str(HERE / "evidence_crops.png"), paper)
