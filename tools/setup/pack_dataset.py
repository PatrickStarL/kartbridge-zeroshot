#!/usr/bin/env python3
"""Pack a checked collection into the archives of a release and print the pins `dataset.json` holds.

The other half of `unpack_dataset.py`: one archive per kind, `contract_<version>_<kind>.tar.zst`, holding the kind's
folder and its check report side by side, at `zstd -6` on four threads. It prints the `archives` block with each
file's bytes and SHA-256, which is what `dataset.json`'s `release` pins and what the unpacker checks before it unpacks.

The collection must have passed `kartbridge.data.check` first; a kind without its report is not packed.
uv run python tools/setup/pack_dataset.py --version v2 --output runs/release
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from kartbridge.contract import ROOT, load


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        while chunk := source.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--version', required=True, help='The release this packs, as in dataset.json (`v1`, `v2`)')
    parser.add_argument('--output', type=Path, required=True, help='Where the archives go, one per kind')
    parser.add_argument('--kinds', nargs='+', help='Kinds to pack; every kind of the dataset by default')
    parser.add_argument('--root', type=Path, help="Where the collection is; the dataset's root by default")
    parser.add_argument('--level', type=int, default=6, help='zstd level')
    parser.add_argument('--threads', type=int, default=4, help='zstd threads; leave the rest to a training')
    args = parser.parse_args()
    dataset = load('dataset')
    root = args.root or ROOT / dataset['root']
    args.output.mkdir(parents=True, exist_ok=True)
    pins = {}
    for kind in args.kinds or list(dataset['kinds']):
        if dataset['kinds'][kind].get('reference_only'):
            continue
        # The report beside the kind is what makes the archive a release: a collection nobody checked is not one.
        report = (root / f'{kind}.check.json').resolve()
        if not report.is_file():
            raise SystemExit(f'{kind}: no check report at {report}; run kartbridge.data.check --kind {kind} first')
        logs = sorted((root / kind).glob('*.npz'))
        if not logs:
            raise SystemExit(f'{kind}: no logs in {root / kind}')
        archive = args.output / f'contract_{args.version}_{kind}.tar.zst'
        print(f'{kind}: {len(logs)} logs and {report.name}, packing into {archive.name}', flush=True)
        # Paths are relative and the report sits beside the kind's folder, so the unpacker's plain extractall
        # puts both back where the collection had them.
        tar = subprocess.Popen(['tar', '-C', str(root), '-cf', '-', kind, report.name], stdout=subprocess.PIPE)
        zstd = subprocess.Popen(['zstd', f'-{args.level}', f'-T{args.threads}', '-q', '-f', '-o', str(archive)],
                                stdin=tar.stdout)
        tar.stdout.close()
        if tar.wait() != 0 or zstd.wait() != 0:
            raise SystemExit(f'{kind}: tar or zstd failed')
        pins[kind] = {'file': archive.name, 'bytes': archive.stat().st_size, 'sha256': sha256(archive)}
        print(f'{kind}: {pins[kind]["bytes"] / 1e9:.2f} GB', flush=True)
    print(json.dumps(pins, indent=1))
    print(f'\nPaste the block above into configs/contract/dataset.json under release {args.version}, and write the '
          f'unpacking and checking of it into docs/benchmark.md and docs/setup.md.')


if __name__ == '__main__':
    main()
