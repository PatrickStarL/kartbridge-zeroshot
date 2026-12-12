"""Mask v11 (KB_MASK=v11): mask v10 without anything that deletes the upper part of the image, and with a road
detector trained on exact road masks.

1. Road detector: fit on DINO patch tokens with dense labels - every patch of the frame, far road, sky and walls
   included - from exact road masks of 300 generated tracks (collect_pv3.py renders each frame twice, once with the
   road painted one colour), plus the under-the-kart labels of SuperTuxKart's real tracks and of 8 Mario Kart tracks
   (fit_probe_v11.py --model mlp --negw 2: a 64-unit MLP, not-road weighted 2x so off-road ground is not called
   road more often than v10 does). Tokens at 2x input scale were tested and gave almost nothing (KB_SCALE).
2. No fixed sky cut (v9 / v10 set everything above 35% of the height to not-road) and road pieces in the upper part
   are kept: the detector itself says what is sky. Pieces still have to be road by the hysteresis rule and not tiny.
3. Overlay (HUD) mask: closed before it is dilated, so the inside of a minimap band is removed as well.
Everything else as v10 (colour model, edge regions, temporal averaging, empty mask on black frames).
"""
import os
import cv2
import numpy as np

import road_probe as rp
import road_mask_v10 as v10

SKY = float(os.environ.get("KB_V11_SKY", 0.0))          # 0: no cut (v10: 0.35)
FAR_AREA = float(os.environ.get("KB_V11_FAR", 3))         # an upper piece is kept when >= FAR_AREA x the minimum area
LOWER = os.environ.get("KB_V11_LOWER", "1") == "1"       # a piece reaching the lower half is kept at the minimum area
TEMP = v10.TEMP
valid, clean = v10.valid, v10.clean


def overlay_update(st, rgb, kart_px):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    e = cv2.Canny(g, 40, 110, L2gradient=True) > 0
    gf = g.astype(np.float32) / 255
    if "cnt" not in st:
        st.update(cnt=np.zeros(g.shape, np.float32), n=0.0, prev=gf, ov=np.zeros(g.shape, bool), k=0)
    moving = np.abs(gf - st["prev"]).mean() > v10.OV_MOVE
    st["prev"] = gf
    if moving:
        st["cnt"] = v10.OV_DECAY * st["cnt"] + e
        st["n"] = v10.OV_DECAY * st["n"] + 1
        st["k"] += 1
        if st["n"] >= v10.OV_MIN_N and st["k"] % 5 == 0:
            static = ((st["cnt"] / st["n"] >= v10.OV_FRAC) & ~kart_px).astype(np.uint8)
            static = cv2.morphologyEx(static, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            static = cv2.dilate(static, np.ones((3, 3), np.uint8)).astype(bool)
            st["ov"] = rp._fill_holes(static, 30)
    return st["ov"]


def one(pm, rgb, tok, st, details=False):
    v1, v6, v8 = pm.v1, pm.v6, pm.v8
    if pm.post_size is not None:
        rgb = cv2.resize(rgb, pm.post_size, interpolation=cv2.INTER_AREA)
    H, W = rgb.shape[:2]
    f = W / 266.0
    sky = int(SKY * H)
    if not valid(rgb):
        z = np.zeros((H, W), bool)
        return (z, False, dict(pd=pm.p_dino(tok) * 0, prior=z * 0.0, P=z * 0.0, Pr=z * 0.0)) if details else (z, False)
    pd = pm.p_dino(tok)
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    prior = cv2.resize(pd.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    prior = np.clip(v6.guided_filter(grey, prior, r=max(2, int(round(5 * f)))), 0, 1)
    prior[:sky] = 0
    kpx = v6.pix_box(H, W, v6.GAMES[pm.game]["kart"])
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (3, 3), 0), cv2.COLOR_RGB2LAB)
    q = (lab // 16).astype(np.int32)
    idx = q[..., 0] * 256 + q[..., 1] * 16 + q[..., 2]
    k9 = np.ones((rp._odd(9 * f), rp._odd(9 * f)), np.uint8)
    core = cv2.erode((prior > 0.5).astype(np.uint8), k9).astype(bool) & ~kpx
    outside = ~cv2.dilate((prior > 0.5).astype(np.uint8), k9).astype(bool) & ~kpx
    outside[:sky] = False
    hr = np.bincount(idx[core], minlength=4096).astype(np.float32) + 0.5
    hn = np.bincount(idx[outside], minlength=4096).astype(np.float32) + 0.5
    hr /= hr.sum(); hn /= hn.sum()
    pc = cv2.GaussianBlur((hr / (hr + hn))[idx], (rp._odd(5 * f), rp._odd(5 * f)), 1.0 * f)
    P = rp.W_C * pc + (1 - rp.W_C) * prior if core.sum() >= 10 else prior
    P[:sky] = 0
    fb = cv2.bilateralFilter(rgb, rp._odd(7 * f), 35, max(1.0, 5 * f))
    e = cv2.Canny(cv2.cvtColor(fb, cv2.COLOR_RGB2GRAY), 30, 90, L2gradient=True) > 0
    labf = cv2.cvtColor(fb, cv2.COLOR_RGB2LAB)
    for ch in (1, 2):
        e |= cv2.Canny(labf[..., ch], 10, 25, L2gradient=True) > 0
    e &= ~kpx
    edges = pm.re_short(e, max(4, int(round(10 * f))))
    Pr = 0.5 * P + 0.5 * v8.region_mean(P, edges, min_area=max(4, int(round(15 * f * f))))
    Pr[kpx] = prior[kpx]
    if "Pr" in st and st["Pr"].shape == Pr.shape:
        Pr = (1 - TEMP) * Pr + TEMP * st["Pr"]
    st["Pr"] = Pr
    gap = max(3, int(round(rp.GAP * f)))
    bridged = cv2.morphologyEx((Pr >= rp.HI).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, gap), np.uint8)).astype(bool)
    n, cc, s, _ = cv2.connectedComponentsWithStats(bridged.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    min_area = max(8, int(round(rp.MIN_AREA * f * f)))
    for i in range(1, n):
        bottom = s[i, cv2.CC_STAT_TOP] + s[i, cv2.CC_STAT_HEIGHT]
        a = s[i, cv2.CC_STAT_AREA]
        keep[i] = a >= min_area and ((LOWER and bottom >= H // 2) or a >= FAR_AREA * min_area)
    strong = keep[cc]
    road = v1.connected_to((Pr >= rp.LO) | strong, strong)
    road[:sky] = False
    road = rp._fill_holes(road, max(20, int(round(150 * f * f))))
    below = np.zeros((H, W), bool)
    for bx in rp.UNDER[pm.game]:
        below |= v6.pix_box(H, W, bx)
    on_road = road[below].mean() >= 0.5
    road = road | (kpx & on_road) if on_road else road & ~kpx
    if details:
        return road, on_road, dict(pd=pd, prior=prior, P=P, Pr=Pr)
    return road, on_road
