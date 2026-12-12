"""Footprint of every STK library node: union bbox of its .spm meshes (header bbox, offset by the node's
object xyz/scale when the object names the model) and whether anything in it collides.

uv run python -m kartbridge.procgen.library_sizes kartbridge/procgen/library_sizes.json
"""
import glob, json, os, re, struct, sys

import numpy as np

D = os.path.expanduser("~/.cache/PySuperTuxKart2/1.5/data/library")
out = {}
for lib in sorted(os.listdir(D)):
    node = os.path.join(D, lib, "node.xml")
    if not os.path.exists(node):
        continue
    txt = open(node).read()
    boxes = []
    placed = {}
    for m in re.finditer(r"<object ([^>]*)>", txt):
        a = dict(re.findall(r'([\w-]+)="([^"]*)"', m.group(1)))
        if "model" in a:
            placed[a["model"]] = (np.array(list(map(float, a.get("xyz", "0 0 0").split()))),
                                  np.array(list(map(float, a.get("scale", "1 1 1").split()))))
    for f in glob.glob(os.path.join(D, lib, "*.spm")):
        b = open(f, "rb").read(28)
        if len(b) < 28 or b[:2] != b"SP":
            continue
        bb = np.array(struct.unpack_from("<6f", b, 4))
        if not np.all(np.isfinite(bb)) or np.any(np.abs(bb) > 1e4):
            continue
        xyz, sc = placed.get(os.path.basename(f), (np.zeros(3), np.ones(3)))
        boxes.append(np.concatenate([bb[:3] * sc + xyz, bb[3:] * sc + xyz]))
    if not boxes:
        continue
    B = np.array(boxes)
    lo, hi = B[:, :3].min(0), B[:, 3:].max(0)
    inter = set(re.findall(r'interaction="(\w+)"', txt))
    collide = bool(inter - {"ghost", "none"}) or "physics" in txt
    animated = "skeletal-animation=\"true\"" in txt or "scripting" in " ".join(os.listdir(os.path.join(D, lib)))
    out[lib] = dict(lo=[round(x, 2) for x in lo], hi=[round(x, 2) for x in hi], collide=collide, anim=animated)
json.dump(out, open(sys.argv[1], "w"), indent=0)
for k, v in out.items():
    s = np.array(v["hi"]) - np.array(v["lo"])
    print(f"{k:40s} size x{s[0]:6.1f} y{s[1]:6.1f} z{s[2]:6.1f} collide={v['collide']} anim={v['anim']}")
