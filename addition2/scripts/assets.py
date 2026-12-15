#!/usr/bin/env python3
"""Export, import and verify the separately distributed frozen model assets."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
MODEL=ROOT/'models'


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['export','import','check','link'])
    p.add_argument('--bundle',type=Path);p.add_argument('--url');p.add_argument('--sha256')
    p.add_argument('--release',type=Path);p.add_argument('--project',type=Path);p.add_argument('--mobile',type=Path);p.add_argument('--bert',type=Path)
    p.add_argument('--storage',type=Path,default=MODEL)
    p.add_argument('--dataset',choices=['imagenet','coco']);p.add_argument('--path',type=Path)
    a=p.parse_args();entries=json.loads((ROOT/'configs/assets.json').read_text())['entries']
    if a.action=='export':
        if not a.bundle or not all([a.project,a.mobile,a.bert,a.release]):p.error('export requires --bundle, --project, --mobile, --bert and --release')
        roots={'project':a.project,'mobile':a.mobile,'bert':a.bert,'release':a.release}
        # Verify every source before opening the output archive.
        for item in entries:
            source=roots[item['root']]/item['source']
            if sha(source)!=item['sha256']:raise ValueError('Asset SHA256 mismatch: '+str(source))
        a.bundle.parent.mkdir(parents=True,exist_ok=True)
        with tarfile.open(a.bundle,'w:gz',dereference=True,compresslevel=1) as archive:
            for item in entries:archive.add(roots[item['root']]/item['source'],arcname=item.get('archive_path',item['target']),recursive=False)
        checksum=sha(a.bundle);a.bundle.with_suffix(a.bundle.suffix+'.sha256').write_text(checksum+'  '+a.bundle.name+'\n')
        print(checksum,a.bundle)
    elif a.action=='import':
        if a.url:
            if not a.sha256:p.error('--url requires a published archive --sha256')
            a.bundle=a.bundle or ROOT/'build/models.tar.gz';a.bundle.parent.mkdir(parents=True,exist_ok=True)
            urllib.request.urlretrieve(a.url,a.bundle)
        if not a.bundle:p.error('provide --bundle or --url and --sha256')
        if a.sha256 and sha(a.bundle)!=a.sha256:raise ValueError('Archive SHA256 mismatch')
        destination=a.storage.resolve();destination.mkdir(parents=True,exist_ok=True)
        allowed={item.get('archive_path',item['target']):item['target'] for item in entries}
        with tarfile.open(a.bundle,'r:*') as archive:
            for member in archive:
                if not member.isfile() or member.name not in allowed:raise ValueError('Unexpected archive member: '+member.name)
                path=destination/allowed[member.name]
                if not path.resolve().is_relative_to(destination):raise ValueError('Unsafe archive path')
                path.parent.mkdir(parents=True,exist_ok=True)
                with archive.extractfile(member) as source,path.open('wb') as output:
                    import shutil
                    shutil.copyfileobj(source,output)
        for item in entries:
            if sha(destination/item['target'])!=item['sha256']:raise ValueError('Imported asset mismatch: '+item['target'])
        if destination!=MODEL.resolve():
            for relative in ['assets','weights','build/lut']:
                target=MODEL/relative;target.parent.mkdir(parents=True,exist_ok=True)
                if target.exists() or target.is_symlink():
                    if target.resolve()!=(destination/relative).resolve():raise ValueError('Existing asset path: '+str(target))
                else:target.symlink_to(destination/relative,target_is_directory=True)
        print('Verified',len(entries),'frozen assets')
    elif a.action=='check':
        errors=[]
        for item in entries:
            path=MODEL/item['target']
            if not path.is_file() or sha(path)!=item['sha256']:errors.append(item['target'])
        if errors:raise SystemExit('Missing or mismatched assets:\n'+'\n'.join(errors))
        print('All',len(entries),'asset hashes match')
    else:
        if not a.dataset or not a.path:p.error('link requires --dataset and --path')
        target=MODEL/'assets/datasets'/('imagenet-1k' if a.dataset=='imagenet' else 'coco2017')
        source=a.path.resolve()
        if not source.is_dir():raise ValueError('Dataset directory does not exist')
        from datasets import verify
        verify(a.dataset,source)
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() or target.is_symlink():
            if target.resolve()==source:
                print(target,'->',source);return
            raise ValueError('Dataset destination already exists: '+str(target))
        target.symlink_to(source,target_is_directory=True);print(target,'->',source)


if __name__=='__main__':main()
