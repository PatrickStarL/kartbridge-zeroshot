#!/usr/bin/env python3
"""Download the contract's add-on race tracks at their pinned revisions and build a game data folder that holds them.

Every add-on track of configs/contract/splits.json is pinned there by its revision, the archive it came from and a
hash of its unpacked folder. This downloads that archive, unpacks it into runs/data/addons/tracks/<track>/ and checks
the hash, so that every machine trains and scores on the same files. runs/data/addons/stk-1.5/ then mirrors the
built-in game data with links and adds the add-on tracks to its data/tracks/, so the built-in assets are never
written to. The licenses differ per track; each folder keeps its own license file.

uv run python tools/setup/fetch_addons.py                        # the training and unseen add-on tracks
uv run python tools/setup/fetch_addons.py --tracks usc70 jungle_1  # a few, for a quick check
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / 'configs' / 'contract' / 'splits.json'
# The splits whose add-on tracks are downloaded by default; --reference-only adds the tracks that only the
# reference recipes configs/road_varied_4_29.yaml and road_final_280x150.yaml train on.
DEFAULT_SPLITS = ('train', 'unseen_addon')


def unsafe_members(names):
    """Archive members that would land outside the folder they are unpacked into."""
    return [name for name in names
            if PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts]


def folder_hash(folder):
    """One hash of every file in a folder: its path and its content, in path order."""
    digest = hashlib.sha256()
    for path in sorted(item for item in folder.rglob('*') if item.is_file()):
        digest.update(str(path.relative_to(folder)).encode() + b'\0')
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def download(url, path):
    request = urllib.request.Request(url, headers={'User-Agent': 'python-urllib'})
    temporary = path.with_suffix(path.suffix + '.partial')
    with urllib.request.urlopen(request, timeout=60) as response, temporary.open('wb') as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)
    temporary.replace(path)


def link_game_data(builtin, addons, merged):
    """Mirror the built-in data folder with links, then add every unpacked add-on track to its tracks."""
    tracks = merged / 'data' / 'tracks'
    tracks.mkdir(parents=True, exist_ok=True)
    for item in (builtin / 'data').iterdir():
        if item.name != 'tracks' and not (merged / 'data' / item.name).exists():
            (merged / 'data' / item.name).symlink_to(item)
    for track in (builtin / 'data' / 'tracks').iterdir():
        if not (tracks / track.name).exists():
            (tracks / track.name).symlink_to(track)
    added = 0
    for folder in sorted(addons.iterdir()):
        # Some archives wrap the track in one more folder; the game wants the one that holds track.xml.
        found = sorted(folder.rglob('track.xml'))
        if not found or (tracks / folder.name).exists():
            continue
        # Relative, so that the addons folder can be moved as a whole.
        (tracks / folder.name).symlink_to(os.path.relpath(found[0].parent.resolve(), tracks.resolve()))
        added += 1
    return added


def wanted_tracks(splits, names, reference_only):
    """The add-on tracks to fetch with their pins: the named ones, or those of the default splits."""
    if not names:
        chosen = DEFAULT_SPLITS + (('extra_reference_only',) if reference_only else ())
        names = [track for split in chosen for track in splits['splits'][split]]
    pins = {}
    for name in names:
        pin = splits['tracks'][name]
        if pin['source'] == 'addon':
            pins[name] = pin
    return pins


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/data/addons')
    parser.add_argument('--builtin', type=Path, default=ROOT / 'assets/stk-1.5')
    parser.add_argument('--tracks', nargs='+', help='Only these tracks of the contract')
    parser.add_argument('--reference-only', action='store_true',
                        help='Also the 113 tracks that only the reference recipes (road_varied_4_29, road_final_280x150) use')
    args = parser.parse_args()
    splits = json.loads(SPLITS.read_text())
    pins = wanted_tracks(splits, args.tracks, args.reference_only)
    zips, unpacked = args.output / 'zips', args.output / 'tracks'
    zips.mkdir(parents=True, exist_ok=True)
    unpacked.mkdir(parents=True, exist_ok=True)
    mismatched = []
    for count, (name, pin) in enumerate(pins.items(), start=1):
        folder = unpacked / name
        if not folder.exists():
            archive = zips / f'{name}.zip'
            if not archive.exists():
                download(pin['file'], archive)
            with zipfile.ZipFile(archive) as source:
                if unsafe_members(source.namelist()):
                    raise SystemExit(f'{name}: the archive has paths that leave its folder')
                source.extractall(folder)
            archive.unlink()
        if folder_hash(folder) != pin['sha256']:
            mismatched.append(name)
        if count % 20 == 0:
            print(f'{count} of {len(pins)} tracks unpacked and checked', flush=True)
    added = link_game_data(args.builtin.resolve(), unpacked, args.output / 'stk-1.5')
    print(f'{added} add-on tracks linked into {args.output / "stk-1.5"}', flush=True)
    if mismatched:
        raise SystemExit(f'{len(mismatched)} tracks differ from the pinned files (configs/contract/splits.json): '
                         f'{mismatched}. Delete their folders under {unpacked} and run this again; if they still '
                         'differ, the add-on site changed the archive and the track is not the contract\'s.')


if __name__ == '__main__':
    main()
