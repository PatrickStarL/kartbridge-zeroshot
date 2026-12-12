# Dolphin (Felk scripting fork) side of the Mario Kart Wii test. A master process (run_mkw.py) drives it over a socket:
#   ("reset", savestate)  -> load a Time Trial savestate (countdown, no other racers), wait for GO, then hold still for
#                            HOLD frames so the HUD is on screen; reply ("ready", frame at countdown start (no HUD), frame after GO, mem)
#   ("step", stickx, R, L) -> hold A + these for FRAMESKIP frames; reply ("obs", frame, mem)
#   ("quit",)
# Frames are sent as 417x228 RGB bytes. They come from an on_framedrawn callback (a copy made inside the event):
# awaiting event.framedrawn() and reading the buffer later gave corrupted images.
import os
import sys
# Dolphin's embedded Python finds numpy and PIL in the training environment's site-packages.
if os.environ.get("KART_SITE_PACKAGES"):
    sys.path.append(os.environ["KART_SITE_PACKAGES"])
from dolphin import event, savestate, memory, controller
from multiprocessing.connection import Client
from PIL import Image

PORT = int(os.environ.get("KB_MKW_PORT", "26400"))
FRAMESKIP, HOLD, SW, SH = 4, 30, 417, 228
BASE = {"Left": False, "Right": False, "Down": False, "Up": False, "Z": False, "R": False, "L": False,
        "A": False, "B": False, "X": False, "Y": False, "Start": False, "StickX": 0, "StickY": 0,
        "CStickX": 0, "CStickY": 0, "TriggerLeft": 0, "TriggerRight": 0, "AnalogA": 0, "AnalogB": 0,
        "Connected": True}
cur = dict(BASE)
latest = {"f": None}


def on_fd(w, h, data):
    latest["f"] = (w, h, bytes(data))


event.on_framedrawn(on_fd)


def small():
    w, h, d = latest["f"]
    return Image.frombytes("RGB", (w, h), d, "raw").resize((SW, SH), Image.BILINEAR).tobytes()


def rd(base, offs):
    a = memory.read_u32(base)
    for o in offs:
        v = a + o
        a = memory.read_u32(a + o)
    return v


def mem():
    try:
        return dict(race_com=memory.read_f32(rd(0x809BD730, [0xC, 0x0, 0xC])),
                    lap=memory.read_u16(rd(0x809BD730, [0xC, 0x0, 0x24])),
                    stage=memory.read_u32(rd(0x809BD730, [0x28])),
                    speed=memory.read_f32(rd(0x809C18F8, [0x20, 0x0, 0x0, 0x28, 0x20])),
                    # KartCollide surface flags (Wii-RL): bit 6 = touching off-road
                    surf=memory.read_u32(rd(0x809C18F8, [0x20, 0x0, 0x0, 0x18, 0x18, 0x2C])))
    except Exception as e:
        return dict(race_com=0.0, lap=0, stage=-1, speed=0.0, surf=0, err=repr(e))


async def frames(n):
    for _ in range(n):
        controller.set_gc_buttons(0, cur)
        await event.frameadvance()


await frames(120)
conn = Client(("localhost", PORT), authkey=b"kartbridge")
while True:
    msg = conn.recv()
    if msg[0] == "quit":
        conn.close()
        os._exit(0)
    if msg[0] == "reset":
        cur = dict(BASE)
        savestate.load_from_file(msg[1])
        await frames(3)
        before = small()          # countdown start: same camera, no HUD yet
        for _ in range(3000):
            await frames(1)
            m = mem()
            if m["stage"] == 2:
                break
        await frames(HOLD)
        conn.send(("ready", before, small(), mem()))
    elif msg[0] == "step":
        cur = dict(BASE)
        cur["A"] = bool(msg[4]) if len(msg) > 4 else True     # msg[4]: gas (False above the speed cap)
        cur["B"] = bool(msg[5]) if len(msg) > 5 else False    # msg[5]: brake / reverse (used by the stuck reset)
        cur["StickX"] = float(msg[1]); cur["R"] = bool(msg[2]); cur["L"] = bool(msg[3])
        await frames(FRAMESKIP)
        conn.send(("obs", small(), mem()))
