#!/usr/bin/env python3
"""Check source, configuration and bundled model integrity without running experiments."""
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    for path in ROOT.rglob('*.py'):
        if not any(x in path.parts for x in ['build','assets','results','__pycache__']):
            ast.parse(path.read_text(),filename=str(path))
    count=0
    for name in ['integer','mx']:
        catalog=json.loads((ROOT/'configs'/(name+'.json')).read_text())
        for case in catalog.values():
            for source in case['sources']+case.get('hardware_extra_sources',[]):
                path=ROOT/source
                if not path.is_file():raise FileNotFoundError(path)
            count+=1
    manifest=ROOT/'configs/sources.sha256.json'
    if manifest.exists():
        for name,expected in json.loads(manifest.read_text()).items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:
                raise ValueError('Published source changed: '+name)
    release=json.loads((ROOT/'configs/weights.json').read_text())
    for part in release['parts']:
        path=ROOT/'weights'/part['name']
        if not path.is_file() or path.stat().st_size!=part['bytes']:
            raise ValueError('Missing model payload: '+str(path)+'; run git lfs pull')
        with path.open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=part['sha256']:
                raise ValueError('Model payload checksum mismatch: '+str(path))
    print('PASS: Python syntax,',count,'hardware configurations, source hashes and',len(release['parts']),'model payloads')


if __name__=='__main__':main()
