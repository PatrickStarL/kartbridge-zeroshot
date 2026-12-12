#!/bin/bash
# start Qt Dolphin (WSLg display) with a script. $1 = script (default ctl_script.py); extra args after it.
# LIBGL_ALWAYS_SOFTWARE=1 from the caller keeps rendering on the CPU (llvmpipe).
W=${WII_RL:-$(cd "$(dirname "$0")/../.." && pwd)/Wii-RL}
D=${DOLPHIN:-$W/dolphin0/dolphin-emu}
R=${R:-$(cd "$(dirname "$0")/../.." && pwd)/runs/mkw}
S=${1:-$(cd "$(dirname "$0")" && pwd)/ctl_script.py}
export DISPLAY=${DISPLAY:-:0}
exec $D -u ${DUSER:-$R/duser} -b -v "${VB:-OGL}" --no-python-subinterpreters --script $S \
  -C Dolphin.Core.EmulationSpeed=0 -C "Dolphin.DSP.Backend=No Audio Output" ${@:2} \
  -e ${MKW_ISO:-$W/game/mkw.iso}
