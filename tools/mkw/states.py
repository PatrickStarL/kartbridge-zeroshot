#!/usr/bin/env python3
"""Make one Mario Kart Wii savestate per track at its countdown, a time trial or a VS race, for tools/mkw/drive.py.

Wii-RL's savestates are all of Luigi Circuit. This walks the game's menus with fixed controller presses, as found by
hand on 2026-11-23 with the save file that comes with Wii-RL's Dolphin (dolphin0/User/Wii): the strap screen, the
title, the licence "Player", Single Player, Time Trials, Mario, the Standard Kart M, manual drift (the kart drifts
only on a button, which the pipeline never presses). That save has the four cups open from the start, 16 tracks;
the other four cups need races won first, so for those 16 (LOCKED) the menus choose Luigi Circuit and the course id
is then written into the menu's race settings (dolphin_script.py's "settings"), which the race loads instead; the saved
picture shows the track. For each track: the cup, the track, Solo Time Trial (no ghost kart; a
track without ghost data has no such screen, and the extra presses fall on the confirmation, which they do not
change), then the race is run to its countdown and saved there as <name>.sav. A time trial is one kart on the
track, without opponents or item boxes, like the STK evaluation.

With --mode vs the same is done for a VS race (Solo Race) against the eleven CPU karts, with the rules the save
starts with (150cc, CPU Hard, all vehicles, the course chosen) except the items, set to none: a race of driving
alone, to compare our times with the CPU karts'. Our kart starts last on the grid. These go to VSStates/. The item
mode is written into the race settings with the course id: on the Rules screen the cursor does not select (A
does) and presses were lost while it opened, so the menus' setting came out as 2, then 1, never 3.

The course id read from memory must be the track's (COURSES), else the track is reported and skipped. A picture of
each start is saved beside its savestate, to be looked at.

uv run python tools/mkw/states.py --mkw-root $MKW_ROOT --instance 1 --port 26401 --mode vs
"""
import argparse
from pathlib import Path

import cv2

from tools.mkw.drive import Dolphin

# (cup column, cup row, place in the cup, course id, name), the cups open from the start. Course ids are the game's.
COURSES = [
    (0, 0, 0, 0x08, 'luigi_circuit'), (0, 0, 1, 0x01, 'moo_moo_meadows'),
    (0, 0, 2, 0x02, 'mushroom_gorge'), (0, 0, 3, 0x04, 'toads_factory'),
    (1, 0, 0, 0x00, 'mario_circuit'), (1, 0, 1, 0x05, 'coconut_mall'),
    (1, 0, 2, 0x06, 'dk_summit'), (1, 0, 3, 0x07, 'warios_gold_mine'),
    (0, 1, 0, 0x10, 'gcn_peach_beach'), (0, 1, 1, 0x14, 'ds_yoshi_falls'),
    (0, 1, 2, 0x19, 'snes_ghost_valley_2'), (0, 1, 3, 0x1A, 'n64_mario_raceway'),
    (1, 1, 0, 0x1B, 'n64_sherbet_land'), (1, 1, 1, 0x1F, 'gba_shy_guy_beach'),
    (1, 1, 2, 0x17, 'ds_delfino_square'), (1, 1, 3, 0x12, 'gcn_waluigi_stadium'),
]
# The four cups the shipped save keeps locked: (course id, name), reached through Luigi Circuit's place in the menu.
LOCKED = [
    (0x09, 'daisy_circuit'), (0x0F, 'koopa_cape'), (0x0B, 'maple_treeway'), (0x03, 'grumble_volcano'),
    (0x0E, 'dry_dry_ruins'), (0x0A, 'moonview_highway'), (0x0C, 'bowsers_castle'), (0x0D, 'rainbow_road'),
    (0x11, 'gcn_mario_circuit'), (0x16, 'ds_peach_gardens'), (0x13, 'gcn_dk_mountain'), (0x1C, 'n64_bowsers_castle'),
    (0x1E, 'gba_bowser_castle_3'), (0x1D, 'n64_dks_jungle_parkway'), (0x15, 'ds_desert_hills'),
    (0x18, 'snes_mario_circuit_3'),
]
ITEMS_NONE = 3                                    # the race settings' item mode for the Rules' "None"
A, DOWN, RIGHT = {'A': True}, {'Down': True}, {'Right': True}


def to_course_select(dolphin, mode):
    """From the boot to the course select of Time Trials or VS Race with Mario in the Standard Kart M, manual drift."""
    dolphin.press({}, 1, 300)
    for wait in (240, 240, 180, 330):            # strap screen, title, licence, Single Player
        dolphin.press(A, 4, wait)
    dolphin.press(DOWN, 6, 30)                    # Time Trials
    if mode != 'time_trial':
        dolphin.press(DOWN, 6, 30)                # VS Race
        dolphin.press(A, 4, 150)                  # on Solo Race; the items are set after the track is chosen
    for wait in (150, 120, 120, 150):            # Time Trials or Solo Race, Mario, Standard Kart M, manual drift
        dolphin.press(A, 4, wait)


def to_countdown(dolphin, column, row, place, mode, course=None):
    """From the course select, the track's solo time trial or VS race, run until its countdown begins; with course,
    the race loads that course id instead of the track chosen."""
    for _ in range(column):
        dolphin.press(RIGHT, 6, 30)
    for _ in range(row):
        dolphin.press(DOWN, 6, 30)
    dolphin.press(A, 4, 60)
    for _ in range(place):
        dolphin.press(DOWN, 6, 30)
    dolphin.press(A, 4, 120 if mode == 'time_trial' else 60)
    if course is not None or mode != 'time_trial':
        dolphin.settings(course, ITEMS_NONE if mode != 'time_trial' else None)
    if mode != 'time_trial':
        state, frame = dolphin.press(A, 4, 240)   # Start? OK
    else:
        dolphin.press(DOWN, 6, 30)
        dolphin.press(DOWN, 6, 30)
        dolphin.press(A, 4, 240)                  # Solo Time Trial
        state, frame = dolphin.press(A, 4, 60)    # OK
    return wait_for_countdown(dolphin, state, frame)


def wait_for_countdown(dolphin, state, frame):
    for _ in range(240):                          # a VS race opens with a longer flyover of the course
        if state.get('stage', 0) >= 1:
            return state, frame
        state, frame = dolphin.press({}, 1, 10)
    return state, frame


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--mkw-root', type=Path, required=True)
    parser.add_argument('--instance', type=int, default=0)
    parser.add_argument('--port', type=int, default=26400)
    parser.add_argument('--tracks', nargs='+', help='Names from COURSES and LOCKED; default: all 32')
    parser.add_argument('--mode', choices=['time_trial', 'vs'], default='time_trial')
    parser.add_argument('--no-menu-state', action='store_true',
                        help='Walk the menus from the start for every track, in a Dolphin of its own, instead of '
                             'saving the course select once: a native Linux build of the fork does not write a '
                             'savestate asked for in the menus')
    args = parser.parse_args()
    out = args.mkw_root / {'time_trial': 'TimeTrialStates', 'vs': 'VSStates'}[args.mode]
    karts = 1 if args.mode == 'time_trial' else 12
    out.mkdir(exist_ok=True)
    start = lambda: Dolphin(args.mkw_root, args.mkw_root / 'game' / 'mkw.iso', args.port, args.instance)
    dolphin = start()
    try:
        to_course_select(dolphin, args.mode)
        menu = out / 'course_select.sav'
        if not args.no_menu_state:
            dolphin.save(menu)
        tracks = [(*entry, False) for entry in COURSES] + [(0, 0, 0, course, name, True) for course, name in LOCKED]
        first = True
        for column, row, place, course, name, locked in tracks:
            if args.tracks and name not in args.tracks:
                continue
            if not args.no_menu_state:
                dolphin.load(menu)
            elif not first:
                dolphin.close()
                dolphin = start()
                to_course_select(dolphin, args.mode)
            first = False
            dolphin.press({}, 1, 30)
            state, frame = to_countdown(dolphin, column, row, place, args.mode, course if locked else None)
            cv2.imwrite(str(out / f'{name}.jpg'), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            items = state.get('item_mode') == ITEMS_NONE or args.mode == 'time_trial'
            if state.get('course') != course or state.get('stage') != 1 or len(state.get('karts', [])) != karts \
                    or not items:
                print(f'{name}: not saved, course {state.get("course")} (wanted {course}), stage {state.get("stage")}, '
                      f'{len(state.get("karts", []))} karts (wanted {karts}), item mode {state.get("item_mode")}',
                      flush=True)
                continue
            dolphin.save(out / f'{name}.sav')
            print(f'{name}: saved at race completion {state["race_completion"]:.4f}', flush=True)
    finally:
        dolphin.close()


if __name__ == '__main__':
    main()
