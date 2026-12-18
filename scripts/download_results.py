#!/usr/bin/env python3
"""Download the result files of the three arenas and check them against each arena's MANIFEST.txt.

The result files are too large for git. They are attached to the GitHub release `results-v1` as one
archive per arena. This script fetches an archive (or reads it from a local directory), checks its
SHA-256, unpacks it into arenas/<arena>/results/, and checks every file against MANIFEST.txt.

Usage (from any directory):
  python scripts/download_results.py                       # all arenas
  python scripts/download_results.py --arena sepsis_scm
  python scripts/download_results.py --from-dir DIR        # archives already downloaded into DIR

Exit status is 0 only if every requested arena matches its MANIFEST.txt. Standard library only.
"""
import argparse
import hashlib
import os
import posixpath
import shutil
import sys
import tarfile
import tempfile
import urllib.request

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = 'https://github.com/HaochenYe-1/PAIN-PPO-ICLR2027/releases/download/results-v1/{name}'

# name -> (bytes, sha256) of each release archive
ARCHIVES = {
    'clean_corridor': (137433041, '6445f90d5f572c97f2d256f65635ec64aff8636b59e1cfdd5b3728df2b79e7aa'),
    'guarded_maze': (10620404, 'be1d6643ec75546e27b82e8b74e86f6d319492240130f4516b44e098ec671e5c'),
    'sepsis_scm': (17683164, '2fd9c913f06b8260a954c61b66c58b5442898c5dfc5fb0573b7ebccf7816324f'),
}
CHUNK = 1 << 20


class Mismatch(Exception):
    pass


def archive_name(arena):
    return f'results_{arena}.tar.gz'


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(CHUNK), b''):
            h.update(block)
    return h.hexdigest()


def read_manifest(arena):
    """Return {relative path: (bytes, sha256)} from arenas/<arena>/results/MANIFEST.txt."""
    path = os.path.join(REPO_ROOT, 'arenas', arena, 'results', 'MANIFEST.txt')
    rows = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n')
            if not line.strip() or line.startswith('#'):
                continue
            rel, size, digest = line.split('\t')
            rows[rel] = (int(size), digest)
    return rows


def check_files(base, manifest):
    """Compare the files under base with the manifest. Return a list of problems (empty if all match)."""
    problems = []
    present = set()
    for d, _, files in os.walk(base):
        for fn in files:
            if fn == '.DS_Store':           # macOS folder metadata
                continue
            rel = os.path.relpath(os.path.join(d, fn), base).replace(os.sep, '/')
            if rel != 'MANIFEST.txt':
                present.add(rel)
    for rel in sorted(manifest):
        size, digest = manifest[rel]
        full = os.path.join(base, *rel.split('/'))
        if rel not in present:
            problems.append(f'missing: {rel}')
        elif os.path.getsize(full) != size:
            problems.append(f'size differs: {rel}')
        elif sha256_file(full) != digest:
            problems.append(f'sha256 differs: {rel}')
    for rel in sorted(present - set(manifest)):
        problems.append(f'not in MANIFEST.txt: {rel}')
    return problems


def fetch(arena, from_dir, workdir):
    """Return the path of the archive, downloaded into workdir or taken from from_dir, after checking it."""
    name = archive_name(arena)
    size, digest = ARCHIVES[arena]
    if from_dir:
        path = os.path.join(from_dir, name)
        if not os.path.isfile(path):
            raise Mismatch(f'{path} not found')
    else:
        path = os.path.join(workdir, name)
        url = URL.format(name=name)
        print(f'  downloading {url} ({size / 1e6:.1f} MB)')
        with urllib.request.urlopen(url, timeout=60) as r, open(path, 'wb') as out:
            shutil.copyfileobj(r, out, CHUNK)
    got = sha256_file(path)
    if os.path.getsize(path) != size or got != digest:
        raise Mismatch(f'{name}: checksum {got} does not match the expected {digest}')
    print(f'  archive sha256 ok: {name}')
    return path


def safe_extract(archive, arena, dest):
    """Unpack the regular files of archive into dest, which stands for arenas/<arena>/results.

    Every member must be a regular file or directory with a relative path under arenas/<arena>/results/
    and no '..' component; links, devices and other member types are refused.
    """
    prefix = f'arenas/{arena}/results/'
    with tarfile.open(archive, 'r:gz') as tar:
        for m in tar:
            name = m.name
            if name.startswith('/') or '\\' in name or (len(name) > 1 and name[1] == ':'):
                raise Mismatch(f'absolute or non-POSIX path in archive: {name!r}')
            parts = name.split('/')
            if '..' in parts:
                raise Mismatch(f'".." in archive path: {name!r}')
            if not (m.isfile() or m.isdir()):
                raise Mismatch(f'link, device or special file in archive: {name!r}')
            norm = posixpath.normpath(name)
            if m.isdir():
                if (norm + '/').startswith(prefix) or prefix.startswith(norm + '/'):
                    continue
                raise Mismatch(f'directory outside {prefix}: {name!r}')
            if not norm.startswith(prefix):
                raise Mismatch(f'file outside {prefix}: {name!r}')
            rel = norm[len(prefix):]
            if rel == 'MANIFEST.txt':
                raise Mismatch('the archive must not contain MANIFEST.txt')
            target = os.path.join(dest, *rel.split('/'))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            src = tar.extractfile(m)
            with open(target, 'wb') as out:
                shutil.copyfileobj(src, out, CHUNK)


def refuse_links(results):
    """Files are moved into results/; a symbolic link there would send them elsewhere."""
    if os.path.islink(results):
        raise Mismatch(f'{results} is a symbolic link; replace it with a directory')
    for d, dirs, files in os.walk(results):
        for fn in dirs + files:
            p = os.path.join(d, fn)
            if os.path.islink(p):
                raise Mismatch(f'symbolic link under results/: {p}; remove it first')


def install(arena, from_dir, force):
    print(f'{arena}:')
    results = os.path.join(REPO_ROOT, 'arenas', arena, 'results')
    refuse_links(results)
    manifest = read_manifest(arena)
    if not force and not check_files(results, manifest):
        print(f'  already present and matching MANIFEST.txt ({len(manifest)} files)')
        return
    with tempfile.TemporaryDirectory(dir=os.path.join(REPO_ROOT, 'arenas', arena), prefix='.download_') as tmp:
        archive = fetch(arena, from_dir, tmp)
        staged = os.path.join(tmp, 'results')
        os.makedirs(staged)
        safe_extract(archive, arena, staged)
        problems = check_files(staged, manifest)
        if problems:
            raise Mismatch(f'{len(problems)} problem(s), first: ' + '; '.join(problems[:5]))
        for d, _, files in os.walk(staged):
            for fn in files:
                rel = os.path.relpath(os.path.join(d, fn), staged)
                target = os.path.join(results, rel)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                os.replace(os.path.join(d, fn), target)
    problems = check_files(results, manifest)
    if problems:
        raise Mismatch(f'{len(problems)} problem(s) in {results}, first: ' + '; '.join(problems[:5]))
    print(f'  {len(manifest)} files match MANIFEST.txt')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--arena', choices=sorted(ARCHIVES) + ['all'], default='all')
    ap.add_argument('--from-dir', metavar='DIR', help='read results_<arena>.tar.gz from DIR instead of downloading')
    ap.add_argument('--force', action='store_true', help='unpack again even if the files already match')
    a = ap.parse_args()
    arenas = sorted(ARCHIVES) if a.arena == 'all' else [a.arena]
    failed = []
    for arena in arenas:
        try:
            install(arena, a.from_dir, a.force)
        except (Mismatch, OSError, tarfile.TarError) as e:
            print(f'  ERROR: {e}', file=sys.stderr)
            failed.append(arena)
    if failed:
        print(f'failed: {", ".join(failed)}', file=sys.stderr)
        return 1
    print('all requested arenas match their MANIFEST.txt')
    return 0


if __name__ == '__main__':
    sys.exit(main())
