"""Runs inside Felk's Dolphin (its embedded Python 3.12, standard library only); started by tools/mkw/drive.py.

It serves Mario Kart Wii to a driver over one TCP connection, in lock step: the emulator waits while the driver
decides. The driver's address is in kartbridge_dolphin.json next to this script, written by the driver. On
connecting it sends its process id, so that the driver can end this Dolphin and no other.

Each message from the driver is a JSON line, answered by a header line and, for "step" and "press", the frame's raw
RGB bytes:
    {"cmd": "load", "path": ...}                  load a savestate
    {"cmd": "save", "path": ...}                  save one
    {"cmd": "step", "stick": s, "a": a, "frames": n}  hold the stick at s in [-1, 1] and the A button (accelerate)
                                                  for n game frames (60 Hz), then report the last frame drawn
    {"cmd": "press", "buttons": {...}, "frames": n, "release": m}  for the menus: hold these controller fields
                                                  for n drawn frames, let go for m, then report the last frame
    {"cmd": "settings", "course": n, "item_mode": m, "player_type": t, "race_player_type": r}
                                                  write race settings (each may be null). In a menu, after a track
                                                  is chosen, into the settings the menus fill, which the race loads:
                                                  the course id, for the tracks the shipped save has locked, the
                                                  item mode (3: none), as the Rules screen would, and our kart's
                                                  player type (0 a player, 1 the game's AI). In a race, our kart's
                                                  type in the race's own settings: set back to 0 after the AI was
                                                  given the kart, the AI keeps driving and the camera is the
                                                  player's view behind the kart again (with 1, a TV-style camera)
    {"cmd": "quit"}
A report holds the frame's width and height and the race state read from memory, or "race": null outside a race:
the race completion (1.0 at the start of lap 1, 4.0 at the finish of the third), the lap, the race stage, the
race's frame counter, the speed, the place, the position, the course id, the item mode, the race completion and
position of every kart in the race (ours first, then the CPU karts; the count is in the race settings) and our
kart's rotation, a quaternion (x, y, z, w) that turns the kart's +z axis to its heading (y is up).

Dolphin's frame events are not game frames (six of them took five game frames, by the race timer on screen), so a
step counts the game's own frame counter, which Wii-RL calls the countdown timer: it runs from the countdown on and
stands still before it, where a step counts drawn frames instead. The memory addresses are those of Wii-RL (github.com/VIPTankz/Wii-RL,
DolphinScript.py), for the European version RMCP01; the course id is read from the race settings (RaceConfig).
"""
import inspect
import json
import os
import socket
import struct
import traceback
from pathlib import Path

from dolphin import controller, event, memory, savestate

HERE = Path(os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe()))))
CONFIG = json.loads((HERE / 'kartbridge_dolphin.json').read_text())


def pointer(base, offsets):
    """The address at the end of a chain of pointers, as Wii-RL resolves it."""
    address = memory.read_u32(base)
    target = address
    for offset in offsets:
        # MEM1 or MEM2 of the Wii; anything else means the race objects do not exist (a menu).
        if not (0x80000000 <= address < 0x81800000 or 0x90000000 <= address < 0x94000000):
            raise ValueError('not in a race')
        target = address + offset
        address = memory.read_u32(target)
    return target


def race_state():
    # The pointers move when a savestate is loaded, so they are resolved at every read.
    player = (0x809BD730, [0xC, 0x0])
    kart = (0x809C18F8, [0x20, 0x0, 0x0])
    try:
        karts = memory.read_u8(pointer(0x809BD728, [0x24]))
        position = pointer(kart[0], kart[1] + [0x8, 0x90, 0x18])
        rotation = pointer(kart[0], kart[1] + [0x8, 0x90, 0x4, 0xF0])
        return {
            'race_completion': memory.read_f32(pointer(player[0], player[1] + [0xC])),
            'lap': memory.read_u16(pointer(player[0], player[1] + [0x24])),
            'race_frame': memory.read_u16(pointer(0x809BD730, [0x22])),
            'stage': memory.read_u32(pointer(0x809BD730, [0x28])),
            'speed': memory.read_f32(pointer(kart[0], kart[1] + [0x28, 0x20])),
            'place': memory.read_u8(pointer(kart[0], kart[1] + [0x18, 0x3C])),
            'position': [memory.read_f32(position + 4 * k) for k in range(3)],
            'course': memory.read_u32(pointer(0x809BD728, [0xB68])),
            'item_mode': memory.read_u32(pointer(0x809BD728, [0xB80])),
            'karts': [memory.read_f32(pointer(player[0], [0xC, 4 * k, 0xC])) for k in range(karts)],
            'kart_positions': [[memory.read_f32(pointer(kart[0], [0x20, 4 * k, 0x0, 0x8, 0x90, 0x18]) + 4 * j)
                                for j in range(3)] for k in range(karts)],
            'rotation': [memory.read_f32(rotation + 4 * k) for k in range(4)],
        }
    except Exception:
        return {'race': None}


NEUTRAL = {'Left': False, 'Right': False, 'Down': False, 'Up': False, 'Z': False, 'R': False, 'L': False,
           'A': False, 'B': False, 'X': False, 'Y': False, 'Start': False,
           'StickX': 0, 'StickY': 0, 'CStickX': 0, 'CStickY': 0, 'TriggerLeft': 0, 'TriggerRight': 0,
           'AnalogA': 0, 'AnalogB': 0, 'Connected': True}


def pad(stick, accelerate):
    return {**NEUTRAL, 'A': bool(accelerate), 'StickX': float(stick)}


held = dict(NEUTRAL)


def hold():
    # Set before every frame: set once, the input is dropped on some frames.
    controller.set_gc_buttons(0, held)


def send(connection, header, payload=b''):
    line = json.dumps(header).encode() + b'\n'
    connection.sendall(struct.pack('<II', len(line), len(payload)) + line + payload)


connection = socket.create_connection((CONFIG['host'], CONFIG['port']))
reader = connection.makefile('rb')
try:
    send(connection, {'pid': os.getpid()})
    for _ in range(4):
        await event.frameadvance()
    event.on_frameadvance(hold)
    while True:
        command = json.loads(reader.readline())
        if command['cmd'] == 'quit':
            break
        if command['cmd'] in ('load', 'save'):
            if command['cmd'] == 'load':
                savestate.load_from_file(command['path'])
                held = dict(NEUTRAL)
            else:
                savestate.save_to_file(command['path'])
            await event.frameadvance()
            send(connection, {command['cmd']: command['path'], **race_state()})
            continue
        if command['cmd'] == 'settings':
            # The race settings the menus fill: the course id at RaceConfig + 0x1758 (found by choosing three tracks)
            # and the item mode 0x18 after it, as in the settings of the race itself (+0xB68 and +0xB80).
            # Our kart's player type: 0x18 into the first player of the menus' scenario (0xC10) or the race's (0x20).
            for key, offset in (('course', 0x1758), ('item_mode', 0x1770), ('player_type', 0xC28),
                                ('race_player_type', 0x38)):
                if command.get(key) is not None:
                    memory.write_u32(pointer(0x809BD728, [offset]), command[key])
            send(connection, {'course': memory.read_u32(pointer(0x809BD728, [0x1758])),
                              'item_mode': memory.read_u32(pointer(0x809BD728, [0x1770]))})
            continue
        if command['cmd'] == 'press':
            held = {**NEUTRAL, **command['buttons']}
            for _ in range(command['frames']):
                width, height, data = await event.framedrawn()
            held = dict(NEUTRAL)
            for _ in range(command.get('release', 0)):
                width, height, data = await event.framedrawn()
            send(connection, {'width': width, 'height': height, **race_state()}, bytes(data))
            continue
        held = pad(command['stick'], command['a'])
        begin = race_state()['race_frame']
        for drawn in range(1, 4 * command['frames'] + 1):
            width, height, data = await event.framedrawn()
            frames = race_state()['race_frame'] - begin
            if frames >= command['frames'] or (frames == 0 and drawn >= command['frames']):
                break
        send(connection, {'width': width, 'height': height, 'drawn': drawn, 'game_frames': frames, **race_state()},
             bytes(data))
except Exception:
    (HERE / 'kartbridge_dolphin_error.txt').write_text(traceback.format_exc())
finally:
    connection.close()
