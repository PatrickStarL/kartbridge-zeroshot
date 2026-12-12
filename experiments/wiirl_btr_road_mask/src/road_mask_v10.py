"""Mask v10 (KB_MASK=v10): mask v9 plus three game-independent changes. No per-game constants beyond the kart box and
the strip under the kart that every game already has.

1. Overlays (HUD, minimap, counters) are found, not listed: a pixel is overlay when it is an image edge in almost every
   frame while the scene moves (the world moves under it, it does not). Found per stream over ~10 s of driving, kept
   across races (a game's HUD sits in the same place every race), faded out when it stops being static (a new
   minimap). Overlay pixels are inpainted out of the frame before DINO sees it. On SuperTuxKart (no HUD in the
   render) this finds nothing and changes nothing.
2. Calibration: the DINO probe was fit on SuperTuxKart, so on another game it ranks road above not-road but its scores
   are squeezed (road at 0.4-0.7 instead of 0.8-1.0) and v9's fixed cutoffs (0.6 / 0.5, colour seeds at 0.5) throw
   the road away. v10 maps each stream's running 10th / 90th percentile of the lower-image score onto 0 / 0.95 (a
   slow average over ~2 s, so one frame with no road in view cannot stretch itself). On SuperTuxKart the map is
   close to identity.
3. Far road is kept: v9 dropped every road piece that does not reach the lower half of the image, so once the kart is
   off the road with the road ahead, the mask was empty and the policy never saw the road again. v10 keeps a piece
   that is large or reaches the lower half. The mask is also averaged with the previous frame (less flicker).
"""
import cv2
import numpy as np

import os

import road_probe as rp

OFF = set(os.environ.get("KB_V10_OFF", "cal,exp").split(","))   # off by default: cal, exp (both hurt on labelled MKW frames)
CALMODE = os.environ.get("KB_V10_CALMODE", "all")         # all: calibrated score everywhere; seeds: colour seeds only

OV_DECAY = 1 - 1 / 150          # ~10 s of moving frames
OV_MIN_N, OV_FRAC, OV_MOVE = 40, 0.8, 0.02
CAL_DECAY = 0.97                # ~2 s
HI_RANGE = (float(os.environ.get("KB_V10_HIMIN", 0.6)), 0.95)   # gain 1 .. 0.95 / min
TEMP = 0.35                     # weight of the previous frame's road score
FAR_AREA = 3                    # a piece above the lower half is kept when >= FAR_AREA x the minimum area


# ---------------------------------------------------------------- 1. overlays
def overlay_update(st, rgb, kart_px):
    """st: per-stream dict kept across races; rgb uint8 (H, W, 3) -> overlay bool (H, W)"""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    e = cv2.Canny(g, 40, 110, L2gradient=True) > 0
    gf = g.astype(np.float32) / 255
    if "cnt" not in st:
        st.update(cnt=np.zeros(g.shape, np.float32), n=0.0, prev=gf, ov=np.zeros(g.shape, bool), k=0)
    moving = np.abs(gf - st["prev"]).mean() > OV_MOVE
    st["prev"] = gf
    if moving:
        st["cnt"] = OV_DECAY * st["cnt"] + e
        st["n"] = OV_DECAY * st["n"] + 1
        st["k"] += 1
        if st["n"] >= OV_MIN_N and st["k"] % 5 == 0:
            static = (st["cnt"] / st["n"] >= OV_FRAC) & ~kart_px
            static = cv2.dilate(static.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            st["ov"] = rp._fill_holes(static, 30)
    return st["ov"]


def clean(rgb, ov):
    if "ov" not in OFF and ov.any():
        rgb = cv2.inpaint(rgb, ov.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    return exposure(rgb)


def exposure(rgb):
    """auto-exposure for dark / flat frames (caves, night, lava light): stretch the lightness so its 1st..99th
    percentile spans the full range; colours are kept. Frames that already use the range are left alone."""
    if "exp" in OFF:
        return rgb
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    L = lab[..., 0].astype(np.float32)
    lo, hi = np.percentile(L, (1, 99))
    if hi - lo >= 180 or hi - lo < 10:
        return rgb
    lab[..., 0] = np.clip((L - lo) * (235.0 / (hi - lo)) + 10, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


# ---------------------------------------------------------------- 2. calibration
def valid(rgb):
    """a frame with a scene in it: not mostly black (fades, respawn, loading); such frames give an empty mask and do not
    update any running state"""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    return (g.mean(1) < 0.06).mean() < 0.3 and g.std() > 0.04


def calibrate(st, pd):
    """pd (gh, gw) DINO road probability -> calibrated: a gain only (0 stays 0), so the stream's running 90th
    percentile of the lower-image score maps to 0.95; the gain is at most 0.95 / HI_RANGE[0]"""
    if "cal" in OFF:
        return pd, 1.0
    gh = pd.shape[0]
    q90 = float(np.quantile(pd[int(0.4 * gh):], 0.9))
    st["hi"] = q90 if "hi" not in st else CAL_DECAY * st["hi"] + (1 - CAL_DECAY) * q90
    gain = 0.95 / float(np.clip(st["hi"], *HI_RANGE))
    return np.clip(pd * gain, 0, 1), gain


# ---------------------------------------------------------------- the mask
def one(pm, rgb, tok, st, details=False):
    """road_probe.ProbeMasker._one (v9) with calibration, far pieces kept, temporal averaging. st: per-race dict."""
    v1, v6, v8 = pm.v1, pm.v6, pm.v8
    if pm.post_size is not None:
        rgb = cv2.resize(rgb, pm.post_size, interpolation=cv2.INTER_AREA)
    H, W = rgb.shape[:2]
    f = W / 266.0
    if not valid(rgb):
        z = np.zeros((H, W), bool)
        return (z, False, dict(pd=pm.p_dino(tok) * 0, prior=z * 0.0, P=z * 0.0, Pr=z * 0.0, gain=0)) if details else (z, False)
    raw = pm.p_dino(tok)
    pd, gain = calibrate(st, raw)
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255

    def up(x):
        x = cv2.resize(x.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        x = np.clip(v6.guided_filter(grey, x, r=max(2, int(round(5 * f)))), 0, 1)
        x[: int(rp.SKY * H)] = 0
        return x
    prior = up(pd)
    seedp = prior
    if CALMODE == "seeds":          # calibrated score only picks the colour model's examples; the mask uses the raw score
        prior = up(raw)
    kpx = v6.pix_box(H, W, v6.GAMES[pm.game]["kart"])
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (3, 3), 0), cv2.COLOR_RGB2LAB)
    q = (lab // 16).astype(np.int32)
    idx = q[..., 0] * 256 + q[..., 1] * 16 + q[..., 2]
    k9 = np.ones((rp._odd(9 * f), rp._odd(9 * f)), np.uint8)
    core = cv2.erode((seedp > 0.5).astype(np.uint8), k9).astype(bool) & ~kpx
    outside = ~cv2.dilate((seedp > 0.5).astype(np.uint8), k9).astype(bool) & ~kpx
    outside[: int(rp.SKY * H)] = False
    hr = np.bincount(idx[core], minlength=4096).astype(np.float32) + 0.5
    hn = np.bincount(idx[outside], minlength=4096).astype(np.float32) + 0.5
    hr /= hr.sum(); hn /= hn.sum()
    pc = cv2.GaussianBlur((hr / (hr + hn))[idx], (rp._odd(5 * f), rp._odd(5 * f)), 1.0 * f)
    P = rp.W_C * pc + (1 - rp.W_C) * prior if core.sum() >= 10 else prior
    P[: int(rp.SKY * H)] = 0
    fb = cv2.bilateralFilter(rgb, rp._odd(7 * f), 35, max(1.0, 5 * f))
    e = cv2.Canny(cv2.cvtColor(fb, cv2.COLOR_RGB2GRAY), 30, 90, L2gradient=True) > 0
    labf = cv2.cvtColor(fb, cv2.COLOR_RGB2LAB)
    for ch in (1, 2):
        e |= cv2.Canny(labf[..., ch], 10, 25, L2gradient=True) > 0
    e &= ~kpx
    edges = pm.re_short(e, max(4, int(round(10 * f))))
    Pr = 0.5 * P + 0.5 * v8.region_mean(P, edges, min_area=max(4, int(round(15 * f * f))))
    Pr[kpx] = prior[kpx]
    if "temp" not in OFF and "Pr" in st and st["Pr"].shape == Pr.shape:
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
        keep[i] = a >= min_area and (bottom >= H // 2 or ("far" not in OFF and a >= FAR_AREA * min_area))
    strong = keep[cc]
    road = v1.connected_to((Pr >= rp.LO) | strong, strong)
    road[: int(rp.SKY * H)] = False
    road = rp._fill_holes(road, max(20, int(round(150 * f * f))))
    below = np.zeros((H, W), bool)
    for bx in rp.UNDER[pm.game]:
        below |= v6.pix_box(H, W, bx)
    on_road = road[below].mean() >= 0.5
    road = road | (kpx & on_road) if on_road else road & ~kpx
    if details:
        return road, on_road, dict(pd=pd, prior=prior, P=P, Pr=Pr, gain=gain)
    return road, on_road
