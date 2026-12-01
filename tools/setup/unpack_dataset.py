#!/usr/bin/env python3
"""Check the contract dataset's downloaded archives against configs/contract/dataset.json and unpack them.

Download the archives of the release first (docs/USAGE.md section 4); unpacking needs the `zstd` command.
uv run python tools/setup/unpack_dataset.py --archives ~/Downloads/kartbridge_dataset_v1
uv run python tools/setup/unpack_dataset.py --archives <folder> --kinds rule own      # some kinds only
"""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tarfile

from stk_algo.contract import load

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        while chunk := source.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--archives', type=Path, required=True, help='The folder the archives were downloaded to')
    parser.add_argument('--kinds', nargs='+', help='Kinds to unpack; all six by default')
    parser.add_argument('--root', type=Path, help="Where to unpack; the dataset's root by default")
    args = parser.parse_args()
    dataset = load('dataset')
    release = dataset['release']
    root = args.root or ROOT / dataset['root']
    root.mkdir(parents=True, exist_ok=True)
    for kind in args.kinds or list(release['archives']):
        pin = release['archives'][kind]
        archive = args.archives / pin['file']
        # Check every archive before unpacking it: a cut-off download fails here, not halfway through training.
        size = archive.stat().st_size
        if size != pin['bytes']:
            raise SystemExit(f'{archive}: {size} bytes, the release says {pin["bytes"]}; download it again')
        if sha256(archive) != pin['sha256']:
            raise SystemExit(f'{archive}: its SHA-256 is not the release\'s; download it again')
        print(f'{kind}: {release["version"]} checked, unpacking into {root}', flush=True)
        decompress = subprocess.Popen(['zstd', '-dc', str(archive)], stdout=subprocess.PIPE)
        with tarfile.open(fileobj=decompress.stdout, mode='r|') as members:
            members.extractall(root, filter='data')
        if decompress.wait() != 0:
            raise SystemExit(f'{archive}: zstd failed')
    print('Now check each kind: uv run python -m stk_algo.data.check --kind <kind>')


if __name__ == '__main__':
    main()
