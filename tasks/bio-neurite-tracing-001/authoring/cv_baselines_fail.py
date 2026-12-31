"""Run with python -B. Only the final scoring step opens the held-out mask."""
import json
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]


def flow(images, anchor):
    xy = np.array(anchor, dtype=float)
    for a, b in zip(images, images[1:]):
        field = cv2.calcOpticalFlowFarneback(a, b, None, .5, 4, 25, 5, 7, 1.5, 0)
        x, y = np.rint(xy).astype(int)
        xy += np.median(field[y-2:y+3, x-2:x+3], axis=(0,1))
        xy = np.clip(xy, 2, np.array(a.shape[::-1])-3)
    return np.rint(xy).astype(int).tolist()


def ncc(images, anchor, radius=16, search=36):
    x,y = anchor
    for a,b in zip(images,images[1:]):
        patch = a[y-radius:y+radius+1,x-radius:x+radius+1]
        r = search + radius
        x0,y0 = max(0,x-r),max(0,y-r)
        response = cv2.matchTemplate(b[y0:y+r+1,x0:x+r+1],patch,cv2.TM_CCOEFF_NORMED)
        dx,dy = cv2.minMaxLoc(response)[3]
        x,y = dx+x0+radius,dy+y0+radius
    return [x,y]


def flood(images, anchor, offset=0):
    # Section-wise contrast normalization, then 26-connected flood through
    # membrane-poor regions. Select the deepest pixel in the last footprint.
    open_set = []
    for frame in images:
        smooth = cv2.GaussianBlur(frame,(7,7),1.4)
        threshold, _ = cv2.threshold(smooth,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        open_set.append(smooth > threshold-offset)
    open_set = np.stack(open_set)
    x,y = anchor
    _, indices = ndi.distance_transform_edt(~open_set[0],return_indices=True)
    sy,sx = indices[:,y,x]
    seed = np.zeros_like(open_set)
    seed[0,sy,sx] = True
    filled = ndi.binary_propagation(seed, structure=np.ones((3,3,3)), mask=open_set)
    if offset and not filled[-1].any():
        # With a dark anchor the nearest bright pixel may be isolated.
        # Try every foreground seed within an 8-pixel disk.
        yy,xx = np.ogrid[:seed.shape[1],:seed.shape[2]]
        seed[0] = open_set[0] & ((xx-x)**2 + (yy-y)**2 <= 64)
        filled = ndi.binary_propagation(seed, structure=np.ones((3,3,3)), mask=open_set)
    if not filled[-1].any():
        return None  # no connected route to the last plane, hence no answer
    distance = ndi.distance_transform_edt(np.pad(filled[-1],1))[1:-1,1:-1]
    return list(map(int,np.unravel_index(distance.argmax(),distance.shape)[::-1]))


def watershed(images, anchor):
    # Marker-controlled basins on inverted grayscale. Match each foreground
    # profile to the basin with largest IoU in the next section.
    footprint = None
    x, y = anchor
    for frame in images:
        smooth = cv2.GaussianBlur(frame,(9,9),2)
        seeds = (smooth == cv2.dilate(smooth,np.ones((17,17),np.uint8))) & (smooth>115)
        markers, _ = ndi.label(seeds)
        labels = ndi.watershed_ift(255-smooth, markers)
        if footprint is None:
            chosen = labels[y,x]
        else:
            shared = np.bincount(labels[footprint], minlength=int(labels.max())+1)
            sizes = np.bincount(labels.ravel())
            iou = shared / (sizes+int(footprint.sum())-shared)
            chosen = iou.argmax()
        footprint = labels == chosen
    distance = ndi.distance_transform_edt(np.pad(footprint,1))[1:-1,1:-1]
    return list(map(int,np.unravel_index(distance.argmax(),distance.shape)[::-1]))


def run():
    anchor = list(map(int,re.search(r"pixel \*\*\((\d+), (\d+)\)",(ROOT/"instruction.md").read_text()).groups()))
    images = [cv2.equalizeHist(np.array(Image.open(p))) for p in sorted((ROOT/"environment/assets").glob("*.png"))]
    points = dict(constant_xy=anchor, farneback=flow(images,anchor),
                  local_ncc=ncc(images,anchor), flood_3d=flood(images,anchor),
                  watershed_iou=watershed(images,anchor), flood_relaxed=flood(images,anchor,24))
    with Image.open(ROOT/"tests/gt_mask.png") as mask:
        scores = {k:dict(end_xy=v,reward=int(v is not None and mask.getpixel(tuple(v))==255)) for k,v in points.items()}
    print(json.dumps(scores,indent=2))
    assert not any(v["reward"] for v in scores.values())


if __name__=="__main__":
    run()
