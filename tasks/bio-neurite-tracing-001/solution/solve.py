"""Trace a thin horizontal neck and the lobe that persists below it.

This oracle uses stack-specific orientation and shape priors. Its only inputs
at run time are the anchor and raw electron micrographs.
"""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ANCHOR = (458, 644)


def profile(frame, rx, ry):
    # A light interior with darker walls on opposed sides. Use several
    # directions to avoid mistaking an isolated edge for an enclosed oval.
    smooth = ndi.gaussian_filter(frame.astype(float), 1.4)
    image = (smooth - smooth.mean()) / smooth.std()
    core = ndi.gaussian_filter(image, (ry/4, rx/4))
    contrast = np.zeros_like(image)
    for angle in np.arange(4)*np.pi/4:
        dy, dx = round(ry*np.sin(angle)), round(rx*np.cos(angle))
        a = np.roll(image, (dy, dx), (0, 1))
        b = np.roll(image, (-dy, -dx), (0, 1))
        contrast += core - (a+b)/2 - 0.2*np.abs(a-b)
    return np.clip(contrast/4, -1.5, 1.5) - 0.3*np.abs(core)


def solve(folder):
    x, y = ANCHOR
    x0, y0 = x-80, y-80
    yy, xx = np.indices((160, 360))
    score = -((yy+y0-y)**2 + (xx+x0-x)**2)/18
    for z, path in enumerate(sorted((folder/"assets").glob("s_*.png"))):
        with Image.open(path) as im:
            data = np.array(im)[y0:y0+160, x0:x0+360]
        if z:
            # The small anchored head ends before the last section. Follow
            # the horizontal connection to the right on the two sections
            # where it is open, then allow slow movement along the bundle.
            if z in (2, 3):
                dx, sx = 65, 16
            elif z <= 9:
                dx, sx = 5, 3
            else:
                dx, sx = 2, 3
            for axis, delta, std in [(0, 0, 2), (1, dx, sx)]:
                best = np.full_like(score, -np.inf)
                for d in range(delta-2*std, delta+2*std+1):
                    moved = np.roll(score, d, axis) - 0.5*((d-delta)/std)**2
                    np.maximum(best, moved, out=best)
                score = best
        radii = (22, 5) if z == 2 else ((18, 11) if z <= 19 else (11, 8))
        score += profile(data, *radii)
        score[:24] = score[-24:] = score[:, :24] = score[:, -24:] = -np.inf
    row, col = np.unravel_index(score.argmax(), score.shape)
    return [int(x0+col), int(y0+row)]


if __name__ == "__main__":
    workspace = Path(sys.argv[1])
    answer = {"end_xy": solve(workspace)}
    (workspace/"answer.json").write_text(json.dumps(answer)+"\n", encoding="utf-8")
