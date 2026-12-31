"""Rebuild into a fresh destination with Python, Pillow, NumPy and SciPy.
Usage: python build.py snemi.zip output_directory
"""
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageSequence
from scipy import ndimage as ndi

ID = 9
Z = list(range(31, 55))
X, Y, SIZE = 16, 16, 992


def sha(b):
    return hashlib.sha256(b).hexdigest()


def centroid(m):
    return np.array(ndi.center_of_mass(m))[::-1]


def core(m):
    d = ndi.distance_transform_edt(m)
    return list(map(int, np.unravel_index(d.argmax(), d.shape)[::-1])), float(d.max())


def dump(path, data):
    path.write_bytes((json.dumps(data, indent=2) + "\n").encode())


def build(raw, labels, root):
    assets = root / "environment/assets"
    private = root / "authoring"
    tests = root / "tests"
    for folder in (assets, private, tests):
        folder.mkdir(parents=True, exist_ok=True)
    assert raw.dtype == np.uint8 and raw.shape[1:] == (1024,1024)
    assert len(raw) > max(Z) and len(labels) > max(Z)
    def transform(a):
        return np.rot90(a[Z, Y:Y+SIZE, X:X+SIZE], 2, axes=(1,2))
    images, ids = transform(raw), transform(labels)
    masks = ids == ID
    assert masks.sum() == (labels[Z] == ID).sum()
    assert ndi.label(masks, np.ones((3,3,3)))[1] == 1
    assert ndi.label(masks)[1] == 1
    # A single 6-connected path survives removal of a 3.5-pixel rim.
    interiors = np.stack([ndi.distance_transform_edt(m) > 3.5 for m in masks])
    cc, _ = ndi.label(interiors)
    assert (set(np.unique(cc[0])) & set(np.unique(cc[-1]))) - {0}
    drift = float(np.linalg.norm(centroid(masks[-1])-centroid(masks[0])))
    assert drift >= 80
    end = np.rint(centroid(masks[-1])).astype(int).tolist()
    assert masks[-1][end[1], end[0]] and 150 <= masks[-1].sum() < SIZE*SIZE*.005
    anchor = [458, 644]
    assert ndi.distance_transform_edt(masks[0])[anchor[1],anchor[0]] >= 8
    assert not masks[-1][anchor[1], anchor[0]]
    audit = []
    sheet = Image.new("RGB", (3*684, 8*224), "#10212b")
    font = ImageFont.load_default(size=16)
    for j, (im, m) in enumerate(zip(images, masks)):
        parts, count2d = ndi.label(m)
        assert count2d == (2 if j == 1 or 4 <= j <= 17 else 1)
        # Mark the profile that leads to the unique endpoint. The
        # right-hand lobe is contiguous with the seed through s_02–03.
        right_edge = np.flatnonzero(m.any(axis=0))[-1]
        mask_part = parts == parts[:, right_edge].max()
        if j < 2:
            mask_part = parts == parts[anchor[1], anchor[0]]
        assert mask_part.any() and not mask_part[0,0]
        if j:
            common = prev & mask_part
            common_area = int(common.sum())
            retention = common_area / int(min(prev.sum(), mask_part.sum()))
            assert common_area >= 150 and retention >= 0.5 and core(common)[1] >= 5
            route = ndi.binary_propagation(route & interiors[j], mask=interiors[j])
        else:
            route = np.zeros_like(m)
            route[anchor[1], anchor[0]] = True
            route = ndi.binary_propagation(route, mask=interiors[0])
        assert np.any(route & mask_part)
        prev = mask_part
        name = f"s_{j:02}.png"
        Image.fromarray(im).save(assets/name)
        point, r = core(mask_part)
        assert r >= 5
        row = dict(file=name, source_z=Z[j], area=int(m.sum()), components=count2d,
                   path_area=int(mask_part.sum()), centroid_xy=centroid(mask_part).tolist(),
                   interior_xy=point, inradius_px=r, nonzero_labels=len(set(np.unique(ids[j]))-{0}))
        if j:
            shared = masks[j-1] & m
            count = int(shared.sum())
            fraction = count/int(min(m.sum(),masks[j-1].sum()))
            radius = core(shared)[1]
            assert count >= 110 and fraction >= .35 and radius >= 5
            row.update(shared_pixels=common_area, fraction_of_smaller=retention,
                       shared_inradius=core(common)[1], full_shared_pixels=count,
                       full_fraction_of_smaller=fraction, full_shared_inradius=radius)
        audit.append(row)
        # Fixed window prevents the disappearing lobe from shifting the view.
        x, y = 540, 644
        window = np.s_[y-50:y+50, x-170:x+170]
        b = m[window]
        assert b.sum()==m.sum()
        tile = Image.fromarray(im[window]).convert("RGB").resize((680,200), Image.Resampling.NEAREST)
        edge = ndi.binary_dilation(b) ^ b
        alpha = Image.fromarray(edge.astype("uint8") * 117).resize(tile.size, Image.Resampling.NEAREST)
        tile.paste((29,245,218),(0,0,*tile.size),alpha)
        if j == 0:
            point = anchor
        if j in (2, 3):
            # Choose the disk in the narrow bridge or the persistent end.
            region = np.zeros_like(m)
            lo,hi = (516,545) if j==2 else (580,630)
            region[:,lo:hi] = route[:,lo:hi]
            distance = ndi.distance_transform_edt(m) * region
            assert distance.max() > 3.5
            point = np.unravel_index(distance.argmax(), m.shape)[::-1]
        dx,dy = 2*(point[0]-x+170)+1,2*(point[1]-y+50)+1
        ImageDraw.Draw(tile).ellipse((dx-3,dy-3,dx+3,dy+3),outline="#ffcd60",width=2)
        u,v = j%3*684+2,j//3*224
        sheet.paste(tile,(u,v+24))
        ImageDraw.Draw(sheet).text((u+4,v+2),f"s_{j:02}    marker ({point[0]}, {point[1]})",font=font,fill="#e5f3f7")
        audit[-1]["marker_xy"] = list(map(int,point))
    assert route[end[1],end[0]]
    sheet.save(private/"evidence_crops.png")
    Image.fromarray(masks[-1].astype("uint8")*255).save(tests/"gt_mask.png")
    dump(tests/"expected.json",dict(end_xy=end))
    dump(private/"trace.json", dict(label=ID, anchor_xy=anchor, drift_px=drift, sections=audit))
    print(anchor, end, drift, sum(p.stat().st_size for p in assets.glob("*.png")))


if __name__ == "__main__":
    with zipfile.ZipFile(sys.argv[1]) as archive:
        def load(name):
            buf = archive.read(name)
            print(name, sha(buf))
            with Image.open(io.BytesIO(buf)) as src:
                return np.stack([np.array(frame) for frame in ImageSequence.Iterator(src)])
        build(load("image/train-input.tif"), load("seg/train-labels.tif"), Path(sys.argv[2]))
