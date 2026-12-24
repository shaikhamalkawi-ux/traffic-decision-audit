"""Download the exact public T-GCN benchmark blobs, validating content before use.
This script does not supply a license to upstream material; review upstream terms.
"""
import base64, hashlib,json,urllib.request
from pathlib import Path
D=Path(__file__).resolve().parents[1]/'data'; D.mkdir(exist_ok=True)
BLOBS={'sz_speed.csv':'9f6331326e34f1e323b84fb91b781250c77a232c','sz_adj.csv':'b9dd5d9d22f2a8aa65cccd3019c194a8cd088ef7','los_speed.csv':'9bd844e313205d354e27c3b2517b5b89f1c7c715','los_adj.csv':'578c2576a29b8546b35bafd37382e1539b8ebb09'}
def git_hash(b):return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
for name,sha in BLOBS.items():
    path=D/name
    if path.exists():
        if git_hash(path.read_bytes())!=sha: raise RuntimeError(f'Existing file mismatch: {path}; do not overwrite it silently.')
        print('VERIFIED',name);continue
    req=urllib.request.Request('https://api.github.com/repos/lehaifeng/T-GCN/git/blobs/'+sha,headers={'Accept':'application/vnd.github+json','User-Agent':'RVC-traffic-reproduction'})
    with urllib.request.urlopen(req,timeout=90) as response:
        metadata=json.load(response)
    b=base64.b64decode(metadata['content']);assert git_hash(b)==sha and len(b)==metadata['size']
    path.write_bytes(b);print('FETCHED AND VERIFIED',name)
