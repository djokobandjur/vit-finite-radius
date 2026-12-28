#!/usr/bin/env python3
"""Verify original weight-ray archives, or retrieve selected release assets via gh."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
REPO = 'djokobandjur/vit-finite-radius'


def inventory():
    pins = {}
    for line in (ROOT / 'registry/E6_Archives.sha256').read_text().splitlines():
        digest, name = line.split('  ', 1)
        if Path(name).name != name or len(digest) != 64 or name in pins:
            raise ValueError('Invalid manifest entry: ' + name)
        pins[name] = digest
    reports = json.loads((ROOT / 'registry/E6_Collection_Reports.json').read_text())
    if len(pins) != 24 or set(pins) != set(reports):
        raise ValueError('Archive registry mismatch')
    return {n: (h, reports[n]['archive_bytes']) for n, h in pins.items()}


def check(path, digest, size):
    if not path.is_file():
        return 'MISSING'
    if path.stat().st_size != size:
        return 'SIZE_MISMATCH'
    with path.open('rb') as f:
        actual = hashlib.file_digest(f, 'sha256').hexdigest()
    return 'PASS' if actual == digest else 'SHA256_MISMATCH'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=['verify', 'fetch'])
    ap.add_argument('--directory', type=Path, required=True)
    ap.add_argument('--tag', help='Actual GitHub release tag; required for fetch')
    ap.add_argument('--name', action='append', help='Exact archive filename; repeat to select multiple')
    args = ap.parse_args()
    pins = inventory()
    names = list(dict.fromkeys(args.name or pins))
    if any(n not in pins for n in names):
        ap.error('Unknown archive filename')
    if args.action == 'fetch' and not args.tag:
        ap.error('--tag is required for fetch')
    directory = args.directory.resolve()
    if args.action == 'fetch':
        directory.mkdir(parents=True, exist_ok=True)
    failures = 0
    for name in names:
        path = directory / name
        digest, size = pins[name]
        status = check(path, digest, size)
        if args.action == 'fetch' and status == 'MISSING':
            with tempfile.TemporaryDirectory(prefix='.e6-', dir=directory) as work:
                result = subprocess.run(['gh', 'release', 'download', args.tag,
                                         '--repo', REPO, '--pattern', name, '--dir', work])
                if result.returncode:
                    status = 'DOWNLOAD_FAILED'
                else:
                    staged = Path(work) / name
                    status = check(staged, digest, size)
                    if status == 'PASS':
                        # Refuse to replace a file appearing during retrieval.
                        if path.exists():
                            status = 'DESTINATION_EXISTS'
                        else:
                            staged.rename(path)
        print(status, name, flush=True)
        failures += status != 'PASS'
    print(f'{len(names)-failures}/{len(names)} PASS', flush=True)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
