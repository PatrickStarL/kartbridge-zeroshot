"""Road-segmentation copy of a generated track: same geometry, files and material names, but every road texture is
plain magenta, every other track texture black, no sky box and no fog. Rendering the same kart poses in this copy
gives the exact road mask of the normal frames (library objects such as trees keep their textures and correctly hide
the road behind them).
  python seg_track.py --tracks pv3_00000,... --src <pv3_tracks> --out <pv3_seg>
"""
import argparse, re, shutil
from pathlib import Path
import cv2, numpy as np
import spm_io

ROAD = (255, 0, 255)
GLOBAL_MAT = Path.home() / ".cache/PySuperTuxKart2/1.5/data/textures/materials.xml"


def global_materials():
    """name -> <material .../> entry of STK's own texture materials (slowdown, max speed, reset, ...)"""
    s = GLOBAL_MAT.read_text()
    out = {}
    for m in re.finditer(r'<material\s[^>]*?name="([^"]+)"[^>]*?(/>|>.*?</material>)', s, re.S):
        out[m.group(1)] = m.group(0)
    return out


def make(src_dir, out_dir):
    src_dir, out_dir = Path(src_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tex, bufs = spm_io.read_spm(src_dir / "proc_track.spm")
    frac = spm_io.road_fraction(tex, bufs, spm_io.read_quads(src_dir / "quads.xml"))
    road = sorted(t for t, (f, a) in frac.items() if f >= 0.5)
    for f in src_dir.iterdir():
        if f.name != "scene.xml":
            shutil.copy(f, out_dir / f.name)
    s = (src_dir / "scene.xml").read_text()
    s = re.sub(r'fog="true"', 'fog="false"', s)
    s = re.sub(r"<sky-box[^>]*/>", '<sky-color rgb="0 0 0"/>', s)
    s = re.sub(r'sun-diffuse="[^"]*"', 'sun-diffuse="255 255 255"', s)
    s = re.sub(r'ambient="[^"]*"', 'ambient="255 255 255"', s)
    (out_dir / "scene.xml").write_text(s)
    for t in tex:
        img = np.zeros((16, 16, 3), np.uint8); img[:] = ROAD[::-1] if t in road else (0, 0, 0)
        cv2.imwrite(str(out_dir / t), img)
    # A texture that is overridden by a file in the track folder loses STK's global material (e.g. the kerb's
    # slowdown), which changes the physics and the replay drifts away from the normal run. Copy those entries into
    # the track's own materials.xml (without the shader, so the flat colour is drawn as is).
    mx = (out_dir / "materials.xml").read_text() if (out_dir / "materials.xml").exists() else "<materials>\n</materials>\n"
    have = set(re.findall(r'name="([^"]+)"', mx))
    gm = global_materials()
    add = [re.sub(r'\sshader="[^"]*"', "", gm[t]) for t in tex if t in gm and t not in have]
    if add:
        mx = mx.replace("</materials>", "  " + "\n  ".join(add) + "\n</materials>")
    (out_dir / "materials.xml").write_text(mx)
    return road


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tracks", required=True); ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for t in a.tracks.split(","):
        print(t, make(Path(a.src) / "tracks" / t, Path(a.out) / "tracks" / t), flush=True)
