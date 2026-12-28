#!/usr/bin/env python3
"""Check and transfer pinned E6 archives to an EXISTING private draft release.
No release creation, deletion, overwrite or publication is performed.
Python 3.11+, GitHub CLI for remote operations. Run from the local PC.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.parse import quote

REPO = 'djokobandjur/vit-finite-radius'


def pins(root):
    result = {}
    registry = root / 'registry'
    records = json.loads((registry / 'E6_Collection_Reports.json').read_text(encoding='utf-8'))
    for line in (registry / 'E6_Archives.sha256').read_text(encoding='utf-8').splitlines():
        sha, name = line.split('  ', 1)
        if name in result or Path(name).name != name or not name.startswith('FR_E6_') or not name.endswith('.tar.gz') or len(sha) != 64 or any(x not in '0123456789abcdef' for x in sha):
            raise ValueError(f'Invalid manifest entry: {name}')
        size = int(records[name]['archive_bytes'])
        if not 0 < size < 2**31:
            raise ValueError(f'Invalid asset size: {name}')
        result[name] = (sha, size)
    if len(result) != 24 or set(result) != set(records) or sum(s for _, s in result.values()) != 14061684995:
        raise ValueError('Unexpected E6 inventory')
    return result


def local_check(directory, expected):
    rows = []
    for name, (sha, size) in expected.items():
        p = directory / name
        if not p.is_file():
            status = 'MISSING'
        elif p.stat().st_size != size:
            status = 'SIZE_MISMATCH'
        else:
            with p.open('rb') as f:
                status = 'PASS' if hashlib.file_digest(f, 'sha256').hexdigest() == sha else 'SHA256_MISMATCH'
        print(status, name, flush=True)
        rows.append({'name': name, 'status': status, 'expected_size': size, 'expected_sha256': sha})
    return rows


def gh(*args):
    return subprocess.check_output(['gh', *args], text=True, encoding='utf-8')


def api(path):
    return json.loads(gh('api', '--hostname', 'github.com', path))


def draft(tag):
    repo = api(f'repos/{REPO}')
    if repo.get('id') != 1513697245 or repo.get('private') is not True or repo.get('full_name') != REPO:
        raise RuntimeError('Expected private repository not confirmed')
    # List releases rather than relying on tag lookup for draft visibility.
    pages = json.loads(gh('api', '--hostname', 'github.com', '--paginate', '--slurp', f'repos/{REPO}/releases?per_page=100'))
    matches = [r for page in pages for r in page if r.get('tag_name') == tag]
    if len(matches) != 1 or matches[0].get('draft') is not True:
        raise RuntimeError('Exactly one existing draft release with the requested tag is required')
    return matches[0]


def assets(release_id):
    pages = json.loads(gh('api', '--hostname', 'github.com', '--paginate', '--slurp', f'repos/{REPO}/releases/{release_id}/assets?per_page=100'))
    result = {}
    for page in pages:
        for a in page:
            name = a['name']
            if name in result:
                raise RuntimeError(f'Duplicate remote asset: {name}')
            result[name] = a
    return result


def match(asset, sha, size):
    return asset.get('state') == 'uploaded' and asset.get('size') == size and asset.get('digest') == 'sha256:' + sha


def remote_transfer(tag, directory, expected, upload):
    release = draft(tag)
    rid = release['id']
    current = assets(rid)
    # Reject collisions before writing anything. Never use --clobber.
    for name, (sha, size) in expected.items():
        if name in current and not match(current[name], sha, size):
            raise RuntimeError(f'Remote asset mismatch or unavailable digest: {name}; no overwrite')
    if upload:
        for name, (sha, size) in expected.items():
            if name in current:
                print('ALREADY VERIFIED', name, flush=True)
                continue
            if draft(tag)['id'] != rid:
                raise RuntimeError('Draft identity changed')
            subprocess.run(['gh', 'release', 'upload', tag, str(directory / name), '--repo', 'github.com/' + REPO], check=True)
            current = assets(rid)
            if name not in current or not match(current[name], sha, size):
                raise RuntimeError(f'Post-upload integrity check failed: {name}')
            print('REMOTE PASS', name, flush=True)
    if draft(tag)['id'] != rid:
        raise RuntimeError('Draft identity changed')
    current = assets(rid)
    rows = []
    for name, (sha, size) in expected.items():
        a = current.get(name)
        status = 'PASS' if a and match(a, sha, size) else ('MISSING' if a is None else 'MISMATCH')
        rows.append({'name': name, 'status': status, 'expected_sha256': sha, 'expected_size': size,
                     'remote_digest': a.get('digest') if a else None,
                     'asset_id': a.get('id') if a else None,
                     'download_url': a.get('browser_download_url') if a else None})
    return {'tag': tag, 'release_id': rid, 'draft': True, 'assets': rows,
            'status': 'PASS' if all(r['status'] == 'PASS' for r in rows) else 'INCOMPLETE'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo-root', type=Path, required=True)
    ap.add_argument('--directory', type=Path, required=True)
    ap.add_argument('--tag')
    ap.add_argument('--action', choices=['local', 'remote', 'upload'], default='local')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.action != 'local' and not a.tag:
        ap.error('--tag required for remote operations')
    if a.out.exists():
        ap.error('--out must not exist')
    expected = pins(a.repo_root)
    directory = a.directory.resolve()
    rows = local_check(directory, expected)
    report = {'repository': REPO, 'local': rows, 'status': 'PASS' if all(r['status'] == 'PASS' for r in rows) else 'INCOMPLETE'}
    try:
        if a.action != 'local' and report['status'] == 'PASS':
            report['remote'] = remote_transfer(a.tag, directory, expected, a.action == 'upload')
            report['status'] = report['remote']['status']
    except Exception as e:
        report['status'] = 'FAIL'
        report['error'] = str(e)
    with a.out.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    print(report['status'], a.out, flush=True)
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
