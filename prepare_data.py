"""Reassemble the original CSV in row order and verify its SHA-256 digest."""
from pathlib import Path
import hashlib, zipfile

def prepare():
    parts = sorted(Path('.').glob('measures_*.zip'))
    if len(parts) != 8:
        raise FileNotFoundError('Keep all 8 numbered data archives beside this file.')
    digest = hashlib.sha256()
    with open('measures_v2.csv', 'wb') as out:
        for i, part in enumerate(parts):
            with zipfile.ZipFile(part) as archive:
                data = archive.read(part.stem + '.csv')
            if i:
                data = data.split(b'\n', 1)[1]
            digest.update(data)
            out.write(data)
    if digest.hexdigest() != '78f3d150f0f2ad9c5dc7ff24dd12c00d386ad530f48c1589ad24fcd88867d3ad':
        raise ValueError('CSV checksum mismatch. Check the archive files.')
    print('Verified measures_v2.csv')

if __name__ == '__main__':
    prepare()
