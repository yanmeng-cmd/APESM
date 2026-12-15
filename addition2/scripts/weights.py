#!/usr/bin/env python3
"""Download and verify final checkpoint parts, then import them for inference."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-url',default='')
    p.add_argument('--part-dir',type=Path,default=ROOT/'weights')
    p.add_argument('--storage',type=Path,required=True)
    a=p.parse_args()
    meta=json.loads((ROOT/'configs/weights.json').read_text())
    # Reuse verified checkpoints after the first import.
    check=subprocess.run([sys.executable,'-B',str(ROOT/'scripts/assets.py'),'check'],capture_output=True,text=True)
    if check.returncode==0:
        print(check.stdout.strip());return
    cache=a.storage.resolve()/'downloads';cache.mkdir(parents=True,exist_ok=True)
    parts=[]
    for part in meta['parts']:
        bundled=a.part_dir/part['name']
        path=bundled if bundled.is_file() else cache/part['name']
        if not path.is_file() or sha(path)!=part['sha256']:
            if not a.base_url:
                raise SystemExit('Missing or invalid bundled weights: '+str(bundled)+'; run git lfs pull before make weights.')
            path=cache/part['name']
            urllib.request.urlretrieve(a.base_url.rstrip('/')+'/'+part['name'],path)
        if sha(path)!=part['sha256']:raise ValueError('Checkpoint part SHA256 mismatch: '+part['name'])
        parts.append(path)
    archive=cache/meta['archive']
    if not archive.is_file() or sha(archive)!=meta['sha256']:
        with archive.open('wb') as output:
            for path in parts:
                with path.open('rb') as source:shutil.copyfileobj(source,output)
    if archive.stat().st_size!=meta['bytes'] or sha(archive)!=meta['sha256']:
        raise ValueError('Combined checkpoint archive does not match the release')
    subprocess.run([sys.executable,'-B',str(ROOT/'scripts/assets.py'),'import','--bundle',str(archive),
                    '--sha256',meta['sha256'],'--storage',str(a.storage)],check=True)


if __name__=='__main__':main()
