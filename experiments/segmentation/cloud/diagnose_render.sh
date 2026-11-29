#!/bin/bash
# Why did the camera check segfault? Separate the camera patch from the renderer. Run on the machine:
#     bash ~/kb/cloud/diagnose_render.sh 2>&1 | tee ~/diagnose.log
# A: official wheel (from uv.lock), qilin's own render path (GraphicsConfig.ld, render on, display off), one race.
# B: the patched wheel, the same.
# C: the patched wheel, reading players[0].camera.
# Each case also runs with __EGL_VENDOR_LIBRARY_FILENAMES forcing the NVIDIA EGL vendor.
set -u
Q=~/kb/qilin
export PATH=$HOME/.local/bin:$PATH
cd $Q
cat > /tmp/render_probe.py <<'EOF'
import os, sys, tempfile
import numpy as np
os.environ["SUPERTUXKART_DATADIR"] = os.path.expanduser("~/kb/qilin/assets/stk-1.5")
d = tempfile.mkdtemp(prefix="stk_")
os.environ["XDG_CONFIG_HOME"], os.environ["XDG_CACHE_HOME"] = d + "/config", d + "/cache"
import pystk2
g = pystk2.GraphicsConfig.ld()
g.screen_width, g.screen_height = 320, 180
g.render, g.display = True, False
pystk2.init(g)
print("init ok", flush=True)
cfg = pystk2.RaceConfig(track="lighthouse", num_kart=1, laps=1, step_size=0.1)
race = pystk2.Race(cfg)
race.start()
print("race started", flush=True)
w = pystk2.WorldState()
for i in range(30):
    race.step()
w.update()
img = np.array(race.render_data[0].image)
print("image", img.shape, img.mean().round(1), flush=True)
if len(sys.argv) > 1:
    cam = w.players[0].camera
    print("camera", None if cam is None else np.array(cam.view).round(2).tolist(), flush=True)
race.stop()
del race
pystk2.clean()
print("clean ok", flush=True)
EOF
run() {
  echo "--- $1"
  timeout 300 uv run --no-sync python /tmp/render_probe.py $2 2>&1 | grep -vE 'MESA|kmsro|^\[(info|warn)' | tail -n 8
  echo "exit ${PIPESTATUS[0]}"
  echo "--- $1, NVIDIA EGL forced"
  __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json \
    timeout 300 uv run --no-sync python /tmp/render_probe.py $2 2>&1 | grep -vE 'MESA|kmsro|^\[(info|warn)' | tail -n 8
  echo "exit ${PIPESTATUS[0]}"
}
uv sync --locked -q
run "A official wheel" ""
uv pip install -q --no-deps --reinstall ~/wheels/*.whl
run "B patched wheel" ""
run "C patched wheel, camera read" "camera"
