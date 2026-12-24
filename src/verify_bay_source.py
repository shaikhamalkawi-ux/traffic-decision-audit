import hashlib,json,urllib.request
from pathlib import Path
P=Path(__file__).resolve().parents[1];D=P/'R05_data';D.mkdir(exist_ok=True)
s=json.loads((P/'r05_bay_source_manifest.json').read_text());p=D/s['speed_file']['file_name']
if not p.exists():raise SystemExit("Download original HDF5 from "+s['speed_file']['url']+" into "+str(p))
assert p.stat().st_size==s['speed_file']['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==s['speed_file']['sha256']
c=s['coordinates'];p=D/c['file_name']
if not p.exists():
 with urllib.request.urlopen(c['url'],timeout=120) as r:b=r.read()
 assert hashlib.sha256(b).hexdigest()==c['sha256'];p.write_bytes(b)
b=p.read_bytes();assert hashlib.sha256(b).hexdigest()==c['sha256'] and hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==c['git_blob']
print('VERIFIED official PEMS-BAY and ID-matched coordinate source')
