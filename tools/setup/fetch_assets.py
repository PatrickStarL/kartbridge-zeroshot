#!/usr/bin/env python3
"""Download the checksum-verified STK 1.5 game assets."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
import time
import urllib.request

URL = "https://github.com/supertuxkart/stk-code/releases/download/1.5/SuperTuxKart-1.5-src.tar.gz"
SIZE = 726_171_140
SHA256 = "33cf8841e4ff4082d80b9248014295bbbea61d14683e86dff100e3ab8f7b27cb"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, default=Path(__file__).resolve().parents[2] / "assets/stk-1.5")
    args = parser.parse_args()
    root = args.asset_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "asset_manifest.json"
    if marker.exists() and json.loads(marker.read_text()).get("archive_sha256") == SHA256 and (root / "data" / "stk_config.xml").exists():
        print("Verified asset manifest already present", flush=True)
        return
    archive = root / "SuperTuxKart-1.5-src.tar.gz"
    if not archive.exists():
        temporary = root / (archive.name + ".partial")
        digest = hashlib.sha256()
        total = 0
        last = time.monotonic()
        with urllib.request.urlopen(URL, timeout=40) as response, temporary.open("wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
                digest.update(chunk)
                total += len(chunk)
                if time.monotonic() - last >= 20:
                    print(f"STK assets: {total / 2**20:.1f}/{SIZE / 2**20:.1f} MiB", flush=True)
                    last = time.monotonic()
        if total != SIZE or digest.hexdigest() != SHA256:
            raise RuntimeError(f"Asset integrity mismatch: bytes={total}, sha256={digest.hexdigest()}")
        temporary.replace(archive)
    else:
        digest = hashlib.sha256()
        with archive.open("rb") as source:
            while chunk := source.read(1 << 20):
                digest.update(chunk)
        if archive.stat().st_size != SIZE or digest.hexdigest() != SHA256:
            raise RuntimeError("Existing archive integrity mismatch")
    count = 0
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            parts = PurePosixPath(member.name).parts
            if "data" not in parts:
                continue
            relative = PurePosixPath(*parts[parts.index("data"):])
            if ".." in relative.parts or relative.is_absolute():
                raise RuntimeError("Unsafe asset archive path")
            if not member.isdir() and not member.isfile():
                continue
            member.name = str(relative)
            source.extract(member, path=root, filter="data")
            count += 1
    if not (root / "data" / "stk_config.xml").is_file():
        raise RuntimeError("Required STK config missing after extraction")
    marker.write_text(json.dumps({"url": URL, "archive_sha256": SHA256,
                                  "archive_bytes": SIZE, "extracted_members": count}, indent=2) + "\n")
    archive.unlink()
    print(f"STK assets ready: {root}; extracted {count} entries", flush=True)


if __name__ == "__main__":
    main()
