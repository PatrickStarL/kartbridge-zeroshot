"""Procedural SuperTuxKart tracks.

Writes ordinary STK track folders (track.xml, scene.xml, quads.xml, graph.xml,
materials.xml, one static .spm mesh) so pystk2 loads them like any shipped track:
same physics, same renderer, same kart, real driveline (distance_down_track works).

Each track (seeded, reproducible):
  centerline  closed centripetal Catmull-Rom through 5-12 jittered polar control points
              (radial noise gives concave bends, S-sections, hairpins), length 450-1300 m,
              rejected if a bend is tighter than ~7 m radius or two parts of the loop come close
  width       7-14 m, smoothly varying +-25 %
  elevation   0-12 m of smooth periodic hills, max grade 12 %
  sides       embankment shoulders down to the ground plane (off-road material slows the kart),
              wall segments of random height/coverage on either side
  props       boxes, pillars and trees off the road
  look        road / ground / wall textures drawn from STK's shared texture library,
              random sky box, sun direction and colour, ambient, fog

    uv run python -m kartbridge.procgen.v1 --n 400 --out ~/.cache/PySuperTuxKart2/1.5/data/tracks --preview preview.png
"""
import argparse
import math
import os
import struct

import numpy as np

ROAD_TEX = ["racetrack_asphalt.jpg", "city_asphalt_2.jpg", "tarmac.jpg", "canyon_dirt_road.jpg",
            "stk_generic_brickRoad_a.png", "stk_generic_dirtRoad_b.png", "stk_generic_hexaBasaltRoad_a.png",
            "stk_genericMineRoad_a.png", "stklama_road_a.png", "stktex_generic_concreteA.png", "concrete_plain.png",
            "city_concrete.png", "stk_generic_runway_a.png", "wood_planks1.jpg", "woodBridge.jpg",
            "stktex_generic_tilesA.png", "stktex_generic_tilesB.png", "dirt.jpg", "stk_generic_dirtA.png",
            "stktex_generic_gravelA.png", "stk_generic_gravalSnow_a.png", "stktex_roadTrail_a.png",
            "stktex_generic_marbleA.png", "marble.jpg", "tiles.png", "concrete2.png"]
GROUND_TEX = ["racetrack_grass.jpg", "grass3.jpg", "grass_dark.jpg", "city_grass.png", "stk_generic_grassC.png",
              "stk_generic_FieldA.png", "stk_generic_FieldB.png", "stk_generic_sand_a.png", "stk_generic_sand_b.png",
              "hd_beach_01_d.png", "cracked-earth-texture.jpg", "stk_generic_dirtGrassA.png", "stktex_earthSnow_a.png",
              "stk_generic_rockSnow_a.png", "stktex_generic_earth_a.png", "city_ground.jpg",
              "stk_genericMineEarth_a.png", "astro_turf.jpg", "rockTograss.jpg", "plants.jpg"]
WALL_TEX = ["racetrack_wall.jpg", "rockwall.jpg", "wall_rock.png", "castelwall.jpg", "beige_bricks.jpg",
            "city_bricks.png", "cottage_wall1.jpg", "cottage_wall2.jpg", "stk_generic_greyWall_a.png",
            "stk_generic_oldbricks_a.png", "stk_generic_wallRock_a.png", "stktex_generic_stoneWallA.png",
            "stktex_cliff_a.png", "stk_generic_rockStrata_a.png", "stk_generic_rockStrata_b.png", "rock_grey.jpg",
            "rock_brown.jpg", "canyon.jpg", "stk_corrugMetal_a.png", "ribbed_steel.jpg", "stktex_generic_WoodC.png",
            "stktex_generic_WoodD.png", "oldWood.png", "mossy_stone.png", "snowrock.jpg", "egypt2.jpg",
            "stk_generic_Stucco_a.png", "stk_plasticPanel_a.png", "city_building_3.png", "crate1_diffuse.jpg"]
BARK_TEX = ["stktex_treeBark_a.png", "stktex_treeBark_b.png", "palmBark.jpg", "tree_cut.jpg"]
LEAF_TEX = ["city_tree_leaves.jpg", "sakura_leaves.jpg", "plants.jpg", "grass_dark.jpg", "tree_zen.jpg"]
SKIES = [["summersky_t.jpg", "summersky_b.jpg", "summersky_e.jpg", "summersky_s.jpg", "summersky_w.jpg", "summersky_n.jpg"],
         ["sky.jpg"] * 6, ["sky2.jpg"] * 6, ["sky3.jpg"] * 6]


# ----------------------------------------------------------------------------- mesh
class Mesh:
    """Triangles grouped by texture; uv in texture tiles (kept small for half floats)."""

    def __init__(self):
        self.buf = {}   # tex -> list of (P (n,3), UV (n,2), T (m,3))

    def add(self, tex, P, UV, T):
        self.buf.setdefault(tex, []).append((np.asarray(P, np.float32), np.asarray(UV, np.float32),
                                             np.asarray(T, np.int64)))

    def strip(self, tex, A, B, uA, uB, v, up=True, both=False):
        """Ribbon between polylines A[i] and B[i] (n,3); u per side, v per row. Faces up (cross.y>0) or both sides."""
        n = len(A)
        P = np.concatenate([A, B]); UV = np.concatenate([np.stack([np.full(n, uA), v], 1), np.stack([np.full(n, uB), v], 1)])
        i = np.arange(n - 1)
        T = np.concatenate([np.stack([i, i + 1, n + i], 1), np.stack([n + i, i + 1, n + i + 1], 1)])
        if up or both:
            a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
            flip = np.cross(b - a, c - a)[:, 1] < 0
            T[flip] = T[flip][:, [0, 2, 1]]
        if both:
            T = np.concatenate([T, T[:, [0, 2, 1]]])
        self.add(tex, P, UV, T)

    def write_spm(self, path):
        # STK renders one buffer per material entry (shipped tracks: exactly one buffer per material),
        # so all pieces of a texture are merged; a texture with >60k vertices gets a second material entry.
        entries = []                                             # (tex, P, UV, T)
        for tex in sorted(self.buf):
            P, UV, T, nv = [], [], [], 0
            for p, uv, t in self.buf[tex]:
                if nv + len(p) > 60000 and P:
                    entries.append((tex, np.concatenate(P), np.concatenate(UV), np.concatenate(T)))
                    P, UV, T, nv = [], [], [], 0
                # keep half-float uv precision: shift each piece to small values (pieces are separate vertices)
                uv = uv - np.floor(uv.min(0))
                P.append(p); UV.append(uv); T.append(t + nv); nv += len(p)
            entries.append((tex, np.concatenate(P), np.concatenate(UV), np.concatenate(T)))
        allP = np.concatenate([e[1] for e in entries])
        out = bytearray(b"SP")
        out += bytes([(1 << 3) | 2, 0x00])                       # version 1, static (SPMN); no normals/colours/tangents
        out += struct.pack("<6f", *allP.min(0), *allP.max(0))
        out += struct.pack("<H", len(entries))
        for tex, _, _, _ in entries:
            nb = tex.encode()
            out += bytes([len(nb)]) + nb + bytes([0])
        out += struct.pack("<H", 1)                              # one group
        out += struct.pack("<H", len(entries))
        for mid, (tex, P, UV, T) in enumerate(entries):
            nv, ni = len(P), T.size
            out += struct.pack("<IIH", nv, ni, mid)
            vert = np.zeros(nv, dtype=[("p", "<f4", 3), ("uv", "<f2", 2)])
            vert["p"], vert["uv"] = P, UV
            out += vert.tobytes()
            out += T.astype("<u2" if nv > 255 else "u1").tobytes()
        open(path, "wb").write(bytes(out))
        return len(allP), sum(e[3].size // 3 for e in entries)


# ----------------------------------------------------------------------------- geometry helpers
def catmull_rom_closed(P, per_seg=40, alpha=0.5):
    K, out = len(P), []
    for i in range(K):
        p0, p1, p2, p3 = P[(i - 1) % K], P[i], P[(i + 1) % K], P[(i + 2) % K]
        t0 = 0.0
        t1 = t0 + np.linalg.norm(p1 - p0) ** alpha
        t2 = t1 + np.linalg.norm(p2 - p1) ** alpha
        t3 = t2 + np.linalg.norm(p3 - p2) ** alpha
        for t in np.linspace(t1, t2, per_seg, endpoint=False):
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    return np.array(out)


def resample_closed(C, ds):
    seg = np.linalg.norm(np.diff(np.vstack([C, C[:1]]), axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    L = s[-1]
    n = int(round(L / ds))
    t = np.linspace(0, L, n, endpoint=False)
    Cc = np.vstack([C, C[:1]])
    return np.stack([np.interp(t, s, Cc[:, 0]), np.interp(t, s, Cc[:, 1])], 1), L


def periodic_noise(rng, n, harmonics, amp):
    t = np.arange(n) / n * 2 * np.pi
    f = np.zeros(n)
    for k in range(1, harmonics + 1):
        f += rng.normal() / k * np.sin(k * t + rng.uniform(0, 2 * np.pi))
    f /= max(np.abs(f).max(), 1e-6)
    return amp * f


def heading(C):
    d = np.roll(C, -1, 0) - np.roll(C, 1, 0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return d


def min_radius(C, ds, win=4):
    th = np.unwrap(np.arctan2(heading(C)[:, 1], heading(C)[:, 0]))
    th = np.concatenate([th, th[:win] + (th[-1] - th[0] + (th[1] - th[0]))])
    dth = np.abs(th[win:] - th[:-win])
    return (win * ds) / max(dth.max(), 1e-6)


def self_clearance(C, ds, skip_m=50.0):
    X = C[::2]
    n = len(X)
    D = np.linalg.norm(X[:, None] - X[None], axis=2)
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    sep = np.minimum(np.abs(i - j), n - np.abs(i - j)) * 2 * ds
    D[sep < skip_m] = np.inf
    return D.min()


# ----------------------------------------------------------------------------- track
def _radial_loop(rng):
    """Smooth star-shaped loop through jittered polar points (flowing circuits)."""
    K = int(rng.integers(10, 24))
    ang = (np.arange(K) + rng.uniform(-0.4, 0.4, K)) / K * 2 * np.pi
    r = rng.uniform(0.25, 1.0, K)
    P = np.stack([r * np.cos(ang), r * np.sin(ang)], 1) * rng.uniform(0.6, 1.4, 2)
    return catmull_rom_closed(P)


def _polyomino_loop(rng):
    """Boundary of a random grid shape, jittered and corner-rounded: serpentines, U-turns, hairpins."""
    G = 9
    for _ in range(100):
        ncell = int(rng.integers(10, 30))
        cells = {(G // 2, G // 2)}
        while len(cells) < ncell:
            x, y = list(cells)[int(rng.integers(len(cells)))]
            dx, dy = [(1, 0), (-1, 0), (0, 1), (0, -1)][int(rng.integers(4))]
            nx, ny = x + dx, y + dy
            if 0 < nx < G - 1 and 0 < ny < G - 1:
                cells.add((nx, ny))
        grid = np.zeros((G, G), bool)
        for c in cells:
            grid[c] = True
        # fill holes (cells not reachable from the border)
        out = np.zeros_like(grid); stack = [(0, 0)]
        while stack:
            x, y = stack.pop()
            if 0 <= x < G and 0 <= y < G and not out[x, y] and not grid[x, y]:
                out[x, y] = True
                stack += [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
        grid = ~out
        # reject pinch points (cells touching only diagonally)
        a, b, c, d = grid[:-1, :-1], grid[1:, 1:], grid[1:, :-1], grid[:-1, 1:]
        if np.any((a & b & ~c & ~d) | (c & d & ~a & ~b)):
            continue
        # boundary edges as directed segments (cell on the left), then chain them
        nxt = {}
        for x in range(G):
            for y in range(G):
                if not grid[x, y]:
                    continue
                if not grid[x, y - 1]: nxt[(x, y)] = (x + 1, y)
                if not grid[x + 1, y]: nxt[(x + 1, y)] = (x + 1, y + 1)
                if not grid[x, y + 1]: nxt[(x + 1, y + 1)] = (x, y + 1)
                if not grid[x - 1, y]: nxt[(x, y + 1)] = (x, y)
        start = next(iter(nxt)); loop = [start]; p = nxt[start]
        while p != start and len(loop) <= len(nxt):
            loop.append(p); p = nxt[p]
        if len(loop) != len(nxt):
            continue
        P = np.array(loop, float)
        # drop collinear vertices, jitter corners, round them (Chaikin corner cutting)
        def turn(i):
            u, v = P[i] - P[i - 1], P[(i + 1) % len(P)] - P[i]
            return u[0] * v[1] - u[1] * v[0]
        keep = [i for i in range(len(P)) if turn(i) != 0]
        P = P[keep] + rng.uniform(-0.18, 0.18, (len(keep), 2))
        for _ in range(int(rng.integers(2, 4))):
            Q = np.empty((2 * len(P), 2))
            Q[0::2] = 0.75 * P + 0.25 * np.roll(P, -1, 0)
            Q[1::2] = 0.25 * P + 0.75 * np.roll(P, -1, 0)
            P = Q
        return P
    raise RuntimeError("no polyomino")


def make_centerline(rng, ds=1.0):
    for _ in range(300):
        kind = "grid" if rng.random() < 0.7 else "radial"
        C = _polyomino_loop(rng) if kind == "grid" else _radial_loop(rng)
        c, s = math.cos(a := rng.uniform(0, 2 * np.pi)), math.sin(a)
        C = (C - C.mean(0)) @ np.array([[c, -s], [s, c]]) * rng.uniform(0.75, 1.3, 2)
        _, L0 = resample_closed(C, 0.01)
        target = rng.uniform(500, 1600)
        C, L = resample_closed(C * (target / L0), ds)
        w0 = rng.uniform(7.0, 14.0)
        if min_radius(C, ds) < max(6.0, 0.5 * w0 + 1.5):
            continue
        if self_clearance(C, ds) < 1.25 * w0 + 9.0:
            continue
        if rng.random() < 0.5:                       # both driving directions
            C = C[::-1].copy()
        return C, L, w0, kind
    raise RuntimeError("no valid centerline")


def generate(seed, out_dir, name=None):
    rng = np.random.default_rng(seed)
    ds = 1.0
    C, L, w0, kind = make_centerline(rng, ds)
    n = len(C)
    s = np.arange(n) * ds
    W = w0 * (1.0 + periodic_noise(rng, n, 4, rng.uniform(0.0, 0.25)))
    A = rng.uniform(0.0, 15.0) if rng.random() < 0.8 else 0.0     # peak-to-peak up to 30 m
    H = periodic_noise(rng, n, int(rng.integers(2, 7)), A)
    grade = np.abs(np.diff(np.append(H, H[0]))) / ds
    gmax = rng.uniform(0.08, 0.18)
    if grade.max() > gmax:
        H *= gmax / grade.max()
    H -= H.min()
    D = heading(C)
    left = np.stack([-D[:, 1], D[:, 0]], 1)          # STK quads: p0 back-left, p1 back-right (left = (-dz, dx))
    ground_y = -0.05

    def P3(xz, y):
        return np.stack([xz[:, 0], y, xz[:, 1]], 1)

    road_tex = rng.choice(ROAD_TEX)
    ground_tex = rng.choice(GROUND_TEX)
    wall_tex = rng.choice(WALL_TEX)
    road_tile = rng.uniform(4.0, 12.0)
    mesh = Mesh()

    # road + shoulders + walls, in chunks of 64 m (closed loop: last chunk wraps to index 0)
    idx_all = np.append(np.arange(n), 0)
    Lp, Rp = C + left * (W / 2)[:, None], C - left * (W / 2)[:, None]
    run = np.maximum(4.0, 2.0 * (H - ground_y))
    Lo, Ro = Lp + left * run[:, None], Rp - left * run[:, None]
    p_wall = rng.uniform(0.0, 1.0)
    wall_h = rng.uniform(0.6, 3.0)
    wall_gap = rng.uniform(0.0, 1.5)

    def wall_mask():
        m, i = np.zeros(n, bool), 0
        on = rng.random() < p_wall
        while i < n:
            k = int(rng.uniform(40, 250))
            m[i:i + k] = on
            i += k
            on = rng.random() < p_wall
        return m

    wl, wr = wall_mask(), wall_mask()
    # v2 edges: per side a cross-section road edge -> crest (bh above road, w1 out) -> plateau -> ground,
    # so the road boundary has relief that depth can see (berms, cuttings) instead of a flush seam.
    prof = {}
    if EDGES:
        for sgn in (1.0, -1.0):
            prof[sgn] = edge_profile(rng, C, W, left, H, sgn, ds, ground_y)
    for c0 in range(0, n, 64):
        idx = idx_all[c0:min(c0 + 65, n + 1)]
        v = (c0 + np.arange(len(idx))) * ds / road_tile
        y = H[idx] + 0.0
        mesh.strip(road_tex, P3(Lp[idx], y), P3(Rp[idx], y), 0.0, W[idx].mean() / road_tile, v)
        gy = np.full(len(idx), ground_y)
        if not EDGES:
            mesh.strip(ground_tex, P3(Lo[idx], gy), P3(Lp[idx], y), 0.0, run[idx].mean() / 8.0, v * road_tile / 8.0)
            mesh.strip(ground_tex, P3(Rp[idx], y), P3(Ro[idx], gy), 0.0, run[idx].mean() / 8.0, v * road_tile / 8.0)
        else:
            for sgn, E in ((1.0, Lp), (-1.0, Rp)):
                bh, w1, pl = (a[idx] for a in prof[sgn])
                out = sgn * left[idx]
                yc = y + bh
                r2 = np.maximum(4.0, 2.0 * (yc - ground_y))
                pts = [P3(E[idx], y), P3(E[idx] + out * w1[:, None], yc), P3(E[idx] + out * (w1 + pl)[:, None], yc),
                       P3(E[idx] + out * (w1 + pl + r2)[:, None], gy)]
                for a, b in zip(pts[:-1], pts[1:]):
                    wdt = float(np.linalg.norm(b - a, axis=1).mean())
                    mesh.strip(ground_tex, a, b, 0.0, max(wdt, 0.1) / 8.0, v * road_tile / 8.0)
        for mask, side in ((wl, 1.0), (wr, -1.0)):
            m = mask[idx]
            if not m.any():
                continue
            for a, b in _runs(m):
                j = idx[a:b + 1]
                if len(j) < 2:
                    continue
                base = C[j] + side * left[j] * (W[j] / 2 + wall_gap)[:, None]
                vv = (c0 + a + np.arange(len(j))) * ds / 4.0
                mesh.strip(wall_tex, P3(base, H[j] - 3.0), P3(base, H[j] + wall_h), 0.0, (wall_h + 3.0) / 4.0, vv,
                           up=False, both=True)

    # ground plane, 100 m tiles
    lo, hi = C.min(0) - 400.0, C.max(0) + 400.0
    gx, gz = np.arange(lo[0], hi[0], 100.0), np.arange(lo[1], hi[1], 100.0)
    for x in gx:
        for z in gz:
            Pq = np.array([[x, ground_y, z], [x + 100, ground_y, z], [x, ground_y, z + 100], [x + 100, ground_y, z + 100]])
            UV = np.array([[0, 0], [10, 0], [0, 10], [10, 10]], float) * (100.0 / 8.0) / 10.0
            T = np.array([[0, 2, 1], [1, 2, 3]])
            a, b, c = Pq[T[:, 0]], Pq[T[:, 1]], Pq[T[:, 2]]
            fl = np.cross(b - a, c - a)[:, 1] < 0
            T[fl] = T[fl][:, [0, 2, 1]]
            mesh.add(ground_tex, Pq, UV, T)

    # props off the road
    nprops = int(rng.integers(10, 160))
    prop_tex = rng.choice(WALL_TEX, 3)
    bark, leaf = rng.choice(BARK_TEX), rng.choice(LEAF_TEX)
    placed = 0
    for _ in range(nprops * 4):
        if placed >= nprops:
            break
        i = int(rng.integers(n))
        side = rng.choice([-1.0, 1.0])
        off = W[i] / 2 + rng.uniform(4.0, 45.0)
        p = C[i] + side * left[i] * off
        if np.min(np.linalg.norm(C - p, axis=1) - W / 2) < 3.5:
            continue
        kind = rng.choice(["box", "pillar", "tree"], p=[0.4, 0.25, 0.35])
        if kind == "box":
            _box(mesh, rng.choice(prop_tex), p, rng.uniform(1, 8), rng.uniform(1, 8), rng.uniform(1, 10), ground_y, rng.uniform(0, np.pi))
        elif kind == "pillar":
            _cyl(mesh, rng.choice(prop_tex), p, rng.uniform(0.3, 2.5), rng.uniform(0.3, 2.5), rng.uniform(2, 15), ground_y)
        else:
            th, tr = rng.uniform(1.5, 4), rng.uniform(0.2, 0.6)
            _cyl(mesh, bark, p, tr, tr, th, ground_y)
            _cyl(mesh, leaf, p, rng.uniform(1.5, 4.5), 0.05, rng.uniform(3, 9), ground_y + th)
        placed += 1

    # ---- files
    name = name or f"proc_{seed:05d}"
    d = os.path.join(out_dir, name)
    os.makedirs(d, exist_ok=True)
    nv, nt = mesh.write_spm(os.path.join(d, "proc_track.spm"))
    _write_xml(d, name, rng, C, Lp, Rp, H, ground_tex)
    return dict(name=name, kind=kind, length=float(L), width=float(w0), hills=float(H.max()), walls=float((wl.mean() + wr.mean()) / 2),
                props=placed, road=road_tex, ground=ground_tex, wall=wall_tex, verts=nv, tris=nt, C=C, W=W)


EDGES = False      # --edges 1: v2 road edges with relief (set from the CLI)


def edge_profile(rng, C, W, left, H, sgn, ds, ground_y):
    """One road side: per-sample crest height bh, crest offset w1, plateau width pl.
    Runs of 40-250 m of flat (flush seam) / berm (0.4-1.8 m bank) / cut (1.5-6 m slope, like a cutting or
    terrain wall), mixed with per-track weights, smoothed over ~15 m, then shrunk where the shoulder would
    reach another part of the road or fold over on the inside of a bend."""
    n = len(C)
    wts = rng.dirichlet([1.0, 2.0, 2.0])
    bh, w1, pl = np.zeros(n), np.full(n, 0.5), np.zeros(n)
    i = 0
    while i < n:
        k = int(rng.uniform(40, 250))
        kind = rng.choice(3, p=wts)
        if kind == 1:
            h = rng.uniform(0.4, 1.8); bh[i:i + k], w1[i:i + k], pl[i:i + k] = h, rng.uniform(1.0, 3.0), rng.uniform(0.0, 2.0)
        elif kind == 2:
            h = rng.uniform(1.5, 6.0); bh[i:i + k], w1[i:i + k], pl[i:i + k] = h, h * rng.uniform(0.7, 2.5), rng.uniform(3.0, 15.0)
        i += k
    ker = np.ones(15) / 15.0

    def smooth(a):
        return np.convolve(np.concatenate([a[-7:], a, a[:7]]), ker, mode="valid")

    bh, w1, pl = smooth(bh), smooth(w1), smooth(pl)
    # room on this side: half the gap to the nearest other part of the road (>= 50 m along the loop)
    X = C[::2]
    d = X[None, :, :] - C[:, None, :]                                  # (n, m, 2)
    dist = np.linalg.norm(d, axis=2)
    j = np.arange(0, n, 2)[None, :]
    sep = np.minimum(np.abs(np.arange(n)[:, None] - j), n - np.abs(np.arange(n)[:, None] - j)) * ds
    on_side = (d * (sgn * left)[:, None, :]).sum(2) > 0.3 * dist
    gap = np.where((sep >= 50.0) & on_side, dist - W[:, None] / 2 - W[j[0]][None, :] / 2, np.inf).min(1)
    room = np.minimum(gap / 2.0 - 1.0, 80.0)
    # inside of a bend: offsets beyond the radius of curvature fold over
    th = np.unwrap(np.arctan2(left[:, 1], left[:, 0]))
    k = np.gradient(np.concatenate([th[-3:] - (th[-1] - th[0] + (th[1] - th[0])), th, th[:3] + (th[-1] - th[0] + (th[1] - th[0]))]), ds)[3:-3]
    k = np.convolve(np.concatenate([k[-5:], k, k[:5]]), np.ones(11) / 11, mode="valid")
    inside = sgn * k > 0
    rad = np.where(inside, 1.0 / np.maximum(np.abs(k), 1e-4) - W / 2, np.inf)
    room = np.minimum(room, 0.7 * rad)
    ext = w1 + pl + np.maximum(4.0, 2.0 * (H + bh - ground_y))
    f = np.clip(room / np.maximum(ext, 1e-3), 0.0, 1.0)
    # continuous shrink factor: min over +-10 m, then smooth
    fm = np.min(np.stack([np.roll(f, s) for s in range(-10, 11)]), 0)
    fm = np.minimum(smooth(fm), f)
    return bh * fm, np.maximum(w1 * fm, 0.3), pl * fm


def _runs(m):
    out, i, n = [], 0, len(m)
    while i < n:
        if m[i]:
            j = i
            while j + 1 < n and m[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def _box(mesh, tex, p, sx, sz, h, y0, rot):
    c, s = math.cos(rot), math.sin(rot)
    corners = np.array([[-sx, -sz], [sx, -sz], [sx, sz], [-sx, sz], [-sx, -sz]]) / 2 @ np.array([[c, s], [-s, c]]) + p
    A = np.stack([corners[:, 0], np.full(5, y0 - 1.0), corners[:, 1]], 1)
    B = np.stack([corners[:, 0], np.full(5, y0 + h), corners[:, 1]], 1)
    per = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(corners, axis=0), axis=1))]) / 4.0
    mesh.strip(tex, A, B, 0.0, (h + 1) / 4.0, per, up=False, both=True)
    top = B[:4]
    mesh.add(tex, top, top[:, [0, 2]] / 4.0, np.array([[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]]))


def _cyl(mesh, tex, p, r0, r1, h, y0, seg=10):
    a = np.linspace(0, 2 * np.pi, seg + 1)
    ring = np.stack([np.cos(a), np.sin(a)], 1)
    A = np.stack([p[0] + r0 * ring[:, 0], np.full(seg + 1, y0 - 0.5), p[1] + r0 * ring[:, 1]], 1)
    B = np.stack([p[0] + r1 * ring[:, 0], np.full(seg + 1, y0 + h), p[1] + r1 * ring[:, 1]], 1)
    mesh.strip(tex, A, B, 0.0, h / 4.0, a / (2 * np.pi) * max(r0, 0.5) * 2, up=False, both=True)


def _write_xml(d, name, rng, C, Lp, Rp, H, ground_tex):
    open(os.path.join(d, "track.xml"), "w").write(
        f'<?xml version="1.0"?>\n<track name="{name}" version="7" groups="proc" designer="procgen" '
        f'music="garden.music" screenshot="screenshot.jpg" smooth-normals="false" default-number-of-laps="3" '
        f'reverse="N" is-during-day="Y" shadows="N">\n</track>\n')
    # sun / sky / fog
    el, az = math.radians(rng.uniform(20, 80)), rng.uniform(0, 2 * math.pi)
    sun = np.array([math.cos(el) * math.cos(az), math.sin(el), math.cos(el) * math.sin(az)]) * 500
    tint = rng.uniform(0.6, 1.0, 3)
    diffuse = (tint * rng.uniform(150, 255)).astype(int)
    ambient = (rng.uniform(0.7, 1.0, 3) * rng.uniform(50, 140)).astype(int)
    fog = rng.random() < 0.4
    fogc = (rng.uniform(0.5, 1.0, 3) * rng.uniform(20, 200)).astype(int)
    sky = SKIES[int(rng.integers(len(SKIES)))]
    # lap counting: lap line at the driveline start, two activation lines at 1/3 and 2/3 of the loop
    n = len(C)
    D = heading(C); lft = np.stack([-D[:, 1], D[:, 0]], 1)

    def cline(i):
        a, b = Lp[i] + lft[i] * 4.0, Rp[i] - lft[i] * 4.0
        return f'p1="{a[0]:.2f} {H[i]:.2f} {a[1]:.2f}" p2="{b[0]:.2f} {H[i]:.2f} {b[1]:.2f}"'

    checks = ('  <checks>\n'
              '    <check-lap kind="lap" same-group="0" other-ids="1"/>\n'
              f'    <check-line kind="activate" other-ids="2" {cline(n // 3)} same-group="1"/>\n'
              f'    <check-line kind="activate" other-ids="0" {cline(2 * n // 3)} same-group="2"/>\n'
              '  </checks>\n')
    open(os.path.join(d, "scene.xml"), "w").write(
        '<?xml version="1.0"?>\n<scene>\n'
        '  <track model="proc_track.spm" x="0" y="0" z="0"/>\n'
        f'  <sun fog="{"true" if fog else "false"}" fog-color="{fogc[0]} {fogc[1]} {fogc[2]}" fog-max="{rng.uniform(0.2, 0.7):.2f}" '
        f'fog-start="{rng.uniform(10, 80):.1f}" fog-end="{rng.uniform(150, 450):.1f}" xyz="{sun[0]:.1f} {sun[1]:.1f} {sun[2]:.1f}" '
        f'sun-diffuse="{diffuse[0]} {diffuse[1]} {diffuse[2]}" ambient="{ambient[0]} {ambient[1]} {ambient[2]}"/>\n'
        f'  <sky-box texture="{" ".join(sky)}"/>\n'
        '  <camera far="1500.0"/>\n' + checks +
        '  <default-start karts-per-row="2" forwards-distance="1.10" sidewards-distance="3.00" upwards-distance="1.10"/>\n'
        '</scene>\n')
    open(os.path.join(d, "materials.xml"), "w").write(
        '<?xml version="1.0"?>\n<materials>\n'
        f'  <material name="{ground_tex}" slowdown-time="{rng.uniform(0.8, 2.0):.2f}" max-speed="{rng.uniform(0.35, 0.7):.2f}"/>\n'
        '</materials>\n')
    # driveline: quads every 4 m
    n = len(C)
    q = np.arange(0, n, 4)
    y = H[q] + 0.05
    Lq = np.stack([Lp[q, 0], y, Lp[q, 1]], 1)
    Rq = np.stack([Rp[q, 0], y, Rp[q, 1]], 1)
    f = lambda v: f"{v[0]:.3f} {v[1]:.3f} {v[2]:.3f}"
    lines = ['<?xml version="1.0"?>', "<quads>", '  <height-testing min="-1.0" max="5.0"/>']
    m = len(q)
    for k in range(m):
        if k == 0:
            p0, p1 = f(Lq[0]), f(Rq[0])
        else:
            p0, p1 = f"{k - 1}:3", f"{k - 1}:2"
        if k == m - 1:
            p2, p3 = "0:1", "0:0"
        else:
            p2, p3 = f(Rq[k + 1]), f(Lq[k + 1])
        lines.append(f'  <quad p0="{p0}" p1="{p1}" p2="{p2}" p3="{p3}"/>')
    lines.append("</quads>")
    open(os.path.join(d, "quads.xml"), "w").write("\n".join(lines) + "\n")
    open(os.path.join(d, "graph.xml"), "w").write(
        f'<?xml version="1.0"?>\n<graph>\n  <node-list from-quad="0" to-quad="{m - 1}"/>\n'
        f'  <edge-loop from="0" to="{m - 1}"/>\n</graph>\n')


def preview(infos, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = len(infos)
    cols = min(6, k)
    rows = (k + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    for ax, inf in zip(np.atleast_1d(axs).ravel(), infos):
        C, W = inf["C"], inf["W"]
        D = heading(C); left = np.stack([-D[:, 1], D[:, 0]], 1)
        for sgn in (1, -1):
            E = C + sgn * left * (W / 2)[:, None]
            ax.plot(E[:, 0], E[:, 1], "k-", lw=0.6)
        ax.plot(C[0, 0], C[0, 1], "ro", ms=3)
        ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(f"{inf['name']} {inf['length']:.0f}m w{inf['width']:.0f} h{inf['hills']:.0f}", fontsize=7)
    for ax in np.atleast_1d(axs).ravel()[k:]:
        ax.axis("off")
    plt.tight_layout(); plt.savefig(path, dpi=110)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--out", type=str, default=os.path.expanduser("~/.cache/PySuperTuxKart2/1.5/data/tracks"))
    ap.add_argument("--preview", type=str, default=None)
    ap.add_argument("--edges", type=int, default=0, help="1: v2 road edges with relief (berms / cuttings)")
    ap.add_argument("--prefix", type=str, default="proc")
    a = ap.parse_args()
    EDGES = bool(a.edges)
    infos = []
    for sd in range(a.start, a.start + a.n):
        inf = generate(sd, a.out, name=f"{a.prefix}_{sd:05d}")
        infos.append(inf)
        print(f"{inf['name']}: L={inf['length']:.0f} w={inf['width']:.1f} hills={inf['hills']:.1f} walls={inf['walls']:.2f} "
              f"props={inf['props']} verts={inf['verts']} tris={inf['tris']} road={inf['road']}", flush=True)
    if a.preview:
        preview(infos[:24], a.preview)
