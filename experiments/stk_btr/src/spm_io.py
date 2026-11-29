"""Read STK .spm meshes (the static format track_gen.py writes: flags 0x0a, one mesh, per-buffer texture id) and
quads.xml, to find which textures of a generated track are the drivable road."""
import struct, re
import numpy as np


def read_spm(path):
    b = open(path, "rb").read()
    assert b[:2] == b"SP", path
    flags, nrm = b[2], b[3] & 1
    o = 4 + 24
    nt, = struct.unpack_from("<H", b, o); o += 2
    tex = []
    for _ in range(nt):
        n = b[o]; t1 = b[o + 1:o + 1 + n].decode(); o += 1 + n
        n = b[o]; o += 1 + n
        tex.append(t1)
    nmesh, nbuf = struct.unpack_from("<HH", b, o); o += 4
    assert nmesh == 1
    bufs = []
    vsz = 12 + (4 if nrm else 0) + 4          # position, packed normal (if any), uv as 2 halves
    assert flags == 0x0a, hex(flags)
    for _ in range(nbuf):
        V, I, mid = struct.unpack_from("<IIH", b, o); o += 10
        raw = np.frombuffer(b, np.uint8, V * vsz, o); o += V * vsz
        P = np.ndarray((V, 3), "<f4", raw.tobytes(), 0, (vsz, 4))
        dt = "<u2" if V > 255 else "u1"
        tri = np.frombuffer(b, dt, I, o).reshape(-1, 3).astype(np.int64); o += I * np.dtype(dt).itemsize
        bufs.append((mid, P.copy(), tri))
    assert o == len(b), (o, len(b))
    return tex, bufs


def read_quads(path):
    """points may refer to an earlier quad's point as "quad:point" """
    s = open(path).read()
    Q = []
    for m in re.finditer(r"<quad ([^/]*)/>", s):
        pts = dict(re.findall(r'(p\d)="([^"]*)"', m.group(1)))
        q = []
        for i in range(4):
            v = pts[f"p{i}"]
            if ":" in v:
                a, c = v.split(":"); q.append(Q[int(a)][int(c)])
            else:
                q.append([float(x) for x in v.split()])
        Q.append(q)
    return np.array(Q)          # (N, 4, 3)


def road_fraction(tex, bufs, Q, dy=1.5):
    """per texture: share of its triangle area whose centroid lies inside a drive quad (x-z) within dy in height"""
    from matplotlib.path import Path as MP
    paths = [MP(q[:, [0, 2]]) for q in Q]
    lo, hi = Q[:, :, [0, 2]].min(1), Q[:, :, [0, 2]].max(1); qy = Q[:, :, 1].mean(1)
    area = {t: [0.0, 0.0] for t in tex}
    for mid, P, tri in bufs:
        A = P[tri]; c = A.mean(1); ar = 0.5 * np.linalg.norm(np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]), axis=1)
        inside = np.zeros(len(c), bool)
        for k in range(len(Q)):
            cand = (~inside) & (c[:, 0] >= lo[k, 0]) & (c[:, 0] <= hi[k, 0]) & (c[:, 2] >= lo[k, 1]) & (c[:, 2] <= hi[k, 1]) & (np.abs(c[:, 1] - qy[k]) < dy)
            if cand.any():
                inside[np.nonzero(cand)[0][paths[k].contains_points(c[cand][:, [0, 2]])]] = True
        area[tex[mid]][0] += ar[inside].sum(); area[tex[mid]][1] += ar.sum()
    return {t: (a / max(b, 1e-9), b) for t, (a, b) in area.items()}
