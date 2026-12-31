"""Binary pixel membership in the held-out expert segmentation."""
import json
import os
from pathlib import Path

from PIL import Image


def unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate key")
        obj[key] = value
    return obj


def reject(token):
    raise ValueError(token)


def grade(path, mask):
    if not path.is_file() or path.is_symlink():
        return 0
    try:
        with path.open(encoding="utf-8") as stream:
            obj = json.load(stream, object_pairs_hook=unique, parse_constant=reject)
    except (OSError, ValueError, RecursionError, OverflowError, MemoryError):
        return 0
    if type(obj) is not dict or set(obj) != {"end_xy"}:
        return 0
    point = obj["end_xy"]
    if type(point) is not list or len(point) != 2:
        return 0
    x, y = point
    if type(x) is not int or type(y) is not int:
        return 0
    if not (0 <= x < mask.width and 0 <= y < mask.height):
        return 0
    return int(mask.getpixel((x, y)) == 255)


if __name__ == "__main__":
    workspace = Path(os.getenv("VLE_WORKSPACE_DIR", "/workspace"))
    logs = Path(os.getenv("VLE_LOG_DIR", "/logs/verifier"))
    logs.mkdir(parents=True, exist_ok=True)
    with Image.open(Path(__file__).with_name("gt_mask.png")) as reference:
        reward = grade(workspace / "answer.json", reference)
    (logs / "report.json").write_text(json.dumps({"reward": reward}) + "\n", encoding="utf-8")
    (logs / "reward.txt").write_text(f"{reward}\n", encoding="ascii")
