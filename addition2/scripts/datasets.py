#!/usr/bin/env python3
"""Download COCO validation data or verify the evaluation dataset files."""
import argparse
import hashlib
from pathlib import Path
import shutil
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
COCO_URLS = {
    'val2017.zip': 'https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip',
    'annotations_trainval2017.zip': 'https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip',
}


def manifest(name):
    path = ROOT / 'configs/datasets' / (name + '.sha256')
    return {relative: digest for digest, relative in
            (line.split('  ', 1) for line in path.read_text().splitlines())}


def verify(name, folder):
    expected = manifest(name)
    actual = {str(p.relative_to(folder)) for p in folder.rglob('*')
              if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg'}}
    images = {p for p in expected if p.lower().endswith(('.jpg', '.jpeg'))}
    if actual != images:
        raise ValueError(f'{name}: image set differs (missing {len(images-actual)}, extra {len(actual-images)})')
    for relative, digest in expected.items():
        path = folder / relative
        if not path.is_file():
            raise ValueError('Missing dataset file: ' + str(path))
        checksum = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                checksum.update(block)
        if checksum.hexdigest() != digest:
            raise ValueError('Dataset checksum mismatch: ' + str(path))
    print(f'Verified {name}: {len(images)} images and matching evaluation files')


def download_coco(folder):
    expected = manifest('coco')
    # Reuse an existing complete dataset without another download.
    if all((folder / relative).is_file() for relative in expected):
        verify('coco', folder)
        return
    cache = folder / '.downloads'
    cache.mkdir(parents=True, exist_ok=True)
    for filename, url in COCO_URLS.items():
        archive = cache / filename
        if not archive.is_file():
            temporary = archive.with_suffix('.part')
            print('Downloading ' + url, flush=True)
            urllib.request.urlretrieve(url, temporary)
            temporary.replace(archive)
        with zipfile.ZipFile(archive) as package:
            for member in package.infolist():
                if member.filename not in expected:
                    continue
                target = folder / member.filename
                if not target.resolve().is_relative_to(folder):
                    raise ValueError('Unsafe archive member: ' + member.filename)
                target.parent.mkdir(parents=True, exist_ok=True)
                with package.open(member) as source, target.open('wb') as output:
                    shutil.copyfileobj(source, output)
    verify('coco', folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['coco', 'check'])
    parser.add_argument('--dataset', choices=['coco', 'imagenet'])
    parser.add_argument('--path', type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.action == 'coco':
            download_coco(args.path.resolve())
        else:
            if not args.dataset:
                parser.error('check requires --dataset')
            verify(args.dataset, args.path.resolve())
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        raise SystemExit(str(error)) from error


if __name__ == '__main__':
    main()
