"""OPTIONAL research reproduction only. Not called by detection app or setup.
Fetch the publicly released CC0 RGB archive fragments and reconstruct ZIP.
Usage: python training/fetch_chand.py PATH_TO_DATA_DIRECTORY
"""
from pathlib import Path
import sys, urllib.request, zipfile, hashlib
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
base='https://raw.githubusercontent.com/praneelchand10/Electronics-Parts-Dataset/main/Colour1/Colour1.zip.'
with (out/'Colour1.zip').open('wb') as target:
    for i in range(1,7):
        url=base+f'{i:03}'
        print('Fetching',url,flush=True)
        with urllib.request.urlopen(url,timeout=90) as response:
            while True:
                b=response.read(1024*1024)
                if not b:break
                target.write(b)
with zipfile.ZipFile(out/'Colour1.zip') as z:
    assert len([n for n in z.namelist() if n.endswith('.png')])==1734
    assert z.testzip() is None
print('Source archive verified:',hashlib.sha256((out/'Colour1.zip').read_bytes()).hexdigest())
