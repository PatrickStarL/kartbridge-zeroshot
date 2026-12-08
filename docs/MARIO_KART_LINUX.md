# Mario Kart Wii on plain Linux

Ported from `qingyang/mkw-linux` (`f9182a0`, `e849db6`, `78f1d9e`). The rest of the setup is [MARIO_KART.md](../../MARIO_KART.md) section 3.

Build Felk's fork natively; its scripting links the system Python. Checked on Ubuntu 24.04 (Qt 6.4, Python 3.12, fork commit `a22afcb`): `smoke` passes, the pipeline finishing Luigi Circuit in 36.1 s of game time. Scores from this build are not mixed with the Windows ones in one table, since the two render differently.

```bash
# Build dependencies: Dolphin's list for Ubuntu plus python3-dev (Qt 6 base, private and svg, the usual codec and input libraries).
git clone --depth 1 --recurse-submodules --shallow-submodules https://github.com/Felk/dolphin.git $MKW_ROOT/felk-dolphin
cmake -S $MKW_ROOT/felk-dolphin -B $MKW_ROOT/felk-dolphin/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLINUX_LOCAL_DEV=true \
    -DPython3_EXECUTABLE=/usr/bin/python3 -DENABLE_ANALYTICS=OFF -DUSE_DISCORD_PRESENCE=OFF   # outside any conda environment
ninja -C $MKW_ROOT/felk-dolphin/build && ln -s ../../Data/Sys $MKW_ROOT/felk-dolphin/build/Binaries/Sys
mkdir $MKW_ROOT/dolphin0 && cp -a <Wii-RL's dolphin0>/User $MKW_ROOT/dolphin0/User      # its settings, as on Windows
sed -i 's/^GFXBackend = .*/GFXBackend = OGL/' $MKW_ROOT/dolphin0/User/Config/Dolphin.ini
ln -s ../felk-dolphin/build/Binaries/dolphin-emu $MKW_ROOT/dolphin0/dolphin-emu
Xvfb :97 -screen 0 1280x1024x24 &  export DISPLAY=:97                                   # or the desktop
uv run python tools/mkw/states.py --mkw-root $MKW_ROOT --no-menu-state                   # about 75 s a track
```

`drive.py` starts `dolphin0/dolphin-emu --user dolphin0/User` when `wslpath` is missing. This build does not write a savestate asked for in the menus (one at a race's countdown is written at once), so `--no-menu-state` walks the menus from the start for every track in a new Dolphin. Wii-RL's eight Luigi Circuit savestates come from the Windows build and were not tried here.
