#!/bin/bash
# start Qt Dolphin (WSLg display) with a script. $1 = script (default ctl_script.py); extra args after it.
# LIBGL_ALWAYS_SOFTWARE=1 from the caller keeps rendering on the CPU (llvmpipe).
D=/path/to/Wii-RL/dolphin0/dolphin-emu
R=/path/to/stk_btr/runs/mkw
S=${1:-/path/to/stk_btr/src/mkw/ctl_script.py}
export DISPLAY=${DISPLAY:-:0}
exec $D -u ${DUSER:-$R/duser} -b -v "${VB:-OGL}" --no-python-subinterpreters --script $S \
  -C Dolphin.Core.EmulationSpeed=0 -C "Dolphin.DSP.Backend=No Audio Output" ${@:2} \
  -e /path/to/Wii-RL/game/mkw.iso
