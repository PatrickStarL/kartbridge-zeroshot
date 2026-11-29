#!/bin/bash
# One-time setup of a cloud GPU machine: Ubuntu 24.04 with the NVIDIA driver, as qilin's (docs/REPRODUCE.md), e.g. AWS
# "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04)". On the 22.04 version of that image (2026-11-24) the
# game rendered through Mesa instead of the NVIDIA driver, at 800x600 whatever size was asked and with the GPU idle;
# step 2 now stops if the render is not 320x180. Run on the machine, from the folder cloud/push.sh copied over:
#     bash ~/kb/cloud/setup_instance.sh 2>&1 | tee ~/setup.log
#
# What it does, each step skipped if already done (safe to rerun after a failure):
#   1. apt packages to build PySuperTuxKart2 (the list of pystk2's own Linux CI) and uv.
#   2. qilin's code (~/kb/qilin, unpacked by push.sh) with his locked environment and the STK 1.5 assets, as in his
#      docs/REPRODUCE.md. Rendering goes through EGL on the NVIDIA driver; no display is needed.
#   3. pystk2 v0.7.4 from source with one change: PyPlayer::update fills players[i].camera again (4 commented-out
#      lines in pystk_cpp/state.cpp). Built as a wheel into ~/wheels and installed into qilin's environment without
#      touching anything else. `uv sync --locked` in ~/kb/qilin puts the official wheel back.
#   4. scripts/cloud_camera_check.py: are the camera matrices right (own kart projects onto itself, depth
#      unprojects onto the road), and geometric 4-class labels on the 6 held-out tracks.
set -euo pipefail
KB=~/kb
Q=$KB/qilin
export PATH=$HOME/.local/bin:$PATH
log() { echo "== $(date +%H:%M:%S) $*"; }

log "1/4 system packages"
if ! dpkg -s libsdl2-dev >/dev/null 2>&1; then
  sudo apt-get update -q
  sudo apt-get install -y -q build-essential cmake git pkg-config zlib1g-dev clang libbluetooth-dev \
    libcurl4-gnutls-dev libfreetype6-dev libharfbuzz-dev libjpeg-dev libogg-dev libopenal-dev libpng-dev \
    libsdl2-dev libvorbis-dev libegl-dev libgl-dev tmux
fi
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

log "2/4 qilin's environment and STK 1.5 assets"
cd $Q
uv sync --locked
uv run python tools/setup/fetch_assets.py
uv run python -c "import pystk2, torch; print('pystk2', pystk2.__file__, 'cuda', torch.cuda.is_available())"
# qilin's SourceEnv refuses a render that is not render_width x render_height; check that here, on the official wheel.
SUPERTUXKART_DATADIR=$Q/assets/stk-1.5 uv run python - <<'EOF'
import os, sys, tempfile
import numpy as np
d = tempfile.mkdtemp(prefix="stk_")
os.environ["XDG_CONFIG_HOME"], os.environ["XDG_CACHE_HOME"] = d + "/config", d + "/cache"
import pystk2
g = pystk2.GraphicsConfig.ld()
g.screen_width, g.screen_height = 320, 180
g.render, g.display = True, False
pystk2.init(g)
race = pystk2.Race(pystk2.RaceConfig(track="lighthouse", num_kart=1))
race.start()
race.step()
shape = np.array(race.render_data[0].image).shape
print("render", shape, flush=True)
os._exit(0 if shape == (180, 320, 3) else 3)
EOF


log "3/4 pystk2 with the camera fill restored"
SRC=~/src/pystk2
if [ ! -d $SRC ]; then
  git clone --branch v0.7.4 --depth 1 --recurse-submodules https://github.com/bpiwowar/pystk2.git $SRC
fi
python3 - "$SRC/pystk_cpp/state.cpp" <<'EOF'
import sys
path = sys.argv[1]
text = open(path).read()
old = """\t\t// if (!GUIEngine::isNoGraphics()) {
\t\t// \tif (!camera)
\t\t// \t\tcamera.reset(new PyCamera());
\t\t// \tcamera->update(player_id);
\t\t// }"""
# Camera::getCamera(n) indexes a vector without a bounds check, and with AI_CONTROL and several karts more players
# than cameras can come through here (a segfault in world.update(), found 2026-11-24); only players with a camera
# get one.
new = """\t\tif (!GUIEngine::isNoGraphics() && player_id >= 0 && (unsigned int)player_id < Camera::getNumCameras()) {
\t\t\tif (!camera)
\t\t\t\tcamera.reset(new PyCamera());
\t\t\tcamera->update(player_id);
\t\t}"""
first = """\t\tif (!GUIEngine::isNoGraphics()) {
\t\t\tif (!camera)
\t\t\t\tcamera.reset(new PyCamera());
\t\t\tcamera->update(player_id);
\t\t}"""
if new in text:
    print("camera patch already applied")
elif old in text or first in text:
    text = text.replace(old, new).replace(first, new)
    print("camera patch applied")
else:
    sys.exit("PyPlayer::update does not look as expected; patch by hand")
# The camera node's stored view matrix is only rebuilt inside its render(), and the shadow pass renders it again
# with other near and far planes, so reading it gave matrices 40-70 m off the kart once it moved (2026-11-24).
# Build both matrices here from the node's current state, as CCameraSceneNode::render() and
# recalculateProjectionMatrix() do.
stale = """\t\tview = n->getViewMatrix();
\t\tprojection = n->getProjectionMatrix();"""
fresh = """\t\tn->updateAbsolutePosition();
\t\tcore::vector3df pos = n->getAbsolutePosition(), target = n->getTarget(), up = n->getUpVector();
\t\tcore::vector3df dir = target - pos;
\t\tdir.normalize();
\t\tup.normalize();
\t\tif (core::equals(core::abs_<f32>(dir.dotProduct(up)), 1.f))
\t\t\tup.X += 0.5f;
\t\tview.buildCameraLookAtMatrixLH(pos, target, up);
\t\tview *= n->getViewMatrixAffector();
\t\tprojection.buildProjectionMatrixPerspectiveFovLH(n->getFOV(), n->getAspectRatio(), n->getNearValue(), n->getFarValue());"""
if fresh in text:
    print("matrix patch already applied")
elif stale in text:
    text = text.replace(stale, fresh)
    print("matrix patch applied")
else:
    sys.exit("PyCamera::update does not look as expected; patch by hand")
open(path, "w").write(text)
EOF
grep -q 'guiengine/engine.hpp' $SRC/pystk_cpp/state.cpp || sed -i '0,/#include "graphics\/camera\/camera.hpp"/s//#include "graphics\/camera\/camera.hpp"\n#include "guiengine\/engine.hpp"/' $SRC/pystk_cpp/state.cpp
mkdir -p ~/wheels
# Rebuilt whenever state.cpp is newer than the wheel (the patch changed).
if ! ls ~/wheels/*.whl >/dev/null 2>&1 || [ $SRC/pystk_cpp/state.cpp -nt "$(ls -t ~/wheels/*.whl | head -1)" ]; then
  rm -f ~/wheels/*.whl
  cd $SRC
  # About 15 to 25 minutes on 8 cores.
  # NO_SHADERC: Ubuntu 22.04 has no shaderc package; it is only for the Vulkan renderer, and pystk2 renders with
  # OpenGL through EGL. The other options are pystk2's own (pyproject.toml), repeated because CMAKE_ARGS replaces them.
  CMAKE_ARGS="-DNO_SHADERC=on -DBUILD_RECORDER=0 -DCHECK_ASSETS=off -DUSE_WIIUSE=off -DUSE_CRYPTO_OPENSSL=off -DUSE_SQLITE3=off" \
  CMAKE_BUILD_PARALLEL_LEVEL=$(nproc) SETUPTOOLS_SCM_PRETEND_VERSION=0.7.4 uv build --wheel --out-dir ~/wheels
fi
cd $Q
uv pip install --no-deps --reinstall ~/wheels/*.whl

log "4/4 camera check"
# --no-sync: a plain `uv run` would sync to the lock file and put the official wheel back.
uv run --no-sync python $KB/scripts/cloud_camera_check.py --asset-root $Q/assets/stk-1.5 --out $KB/results/cloud_camera_check
log "done; results in $KB/results/cloud_camera_check"
