"""
fetch_idfds
    - chapter 18: download the IDF_DS SpeedyBee archive from Zenodo, check its
      MD5 and unpack it into <repo>/data/IDF_DS (git-ignored).

    usage: python tools/fetch_idfds.py [path to an already downloaded zip]

    Zenodo: https://zenodo.org/records/16992976 (CC-BY-4.0). Some cloud
    networks are refused by Zenodo; then download "Speedybee DataSet.zip" in
    a browser and pass its path.
"""
import hashlib, os, sys, urllib.request, zipfile
from pathlib import Path

URL = 'https://zenodo.org/api/records/16992976/files/Speedybee%20DataSet.zip/content'
MD5 = 'fa6210078d8f615118027a5310dfc99c'
DATA = Path(__file__).parents[2] / 'data' / 'IDF_DS'


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main(zip_path=None):
    DATA.mkdir(parents=True, exist_ok=True)
    if zip_path is None:
        zip_path = DATA / 'Speedybee DataSet.zip'
        if not zip_path.exists():
            print(f'downloading {URL} (581 MB) ...')
            urllib.request.urlretrieve(URL, zip_path)
    print('checking MD5 ...')
    if md5(zip_path) != MD5:
        sys.exit(f'MD5 mismatch for {zip_path}: the download is incomplete or a different file')
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():                       # refuse paths that leave the folder
            if info.filename.startswith('/') or '..' in Path(info.filename).parts:
                sys.exit(f'unsafe path in archive: {info.filename}')
        z.extractall(DATA)
    print(f'unpacked into {DATA / "Speedybee DataSet"}')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
