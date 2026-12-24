"""Fetch official STGCN release; reject mismatch. Only two selected CSV members extracted."""
import hashlib,urllib.request,zipfile,json
from pathlib import Path
P=Path(__file__).resolve().parents[1];D=P/'data';D.mkdir(exist_ok=True)
URL='https://raw.githubusercontent.com/VeritasYin/STGCN_IJCAI-18/26308e61a5c61609577c31f39bd432f1768ceacc/dataset/PeMSD7_Full.zip'
SHA='79e03f4b3054ceb19b6c6488b78b2bc8884e4bfaabd9d7266ad5933332fb1580'
BLOB='cdd7a6f80f6a33826bf25646e21d68cf0420b584'
FILES={'PeMSD7_V_228.csv':'9731c9874a05b5ca88f482062760efb0cbf38816721969a072907fe381d6adb7','PeMSD7_W_228.csv':'c558c602b7937fb3ecb3835938fe8f61a34efa4c51e0ae3f61ed93ecc680060e'}
z=D/'PeMSD7_Full.zip'
if not z.exists():
    with urllib.request.urlopen(URL,timeout=120) as response:b=response.read()
    assert hashlib.sha256(b).hexdigest()==SHA and hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==BLOB
    z.write_bytes(b)
b=z.read_bytes();assert hashlib.sha256(b).hexdigest()==SHA and hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==BLOB
with zipfile.ZipFile(z) as archive:
    assert archive.testzip() is None
    for name,sha in FILES.items():
        b=archive.read(name);assert hashlib.sha256(b).hexdigest()==sha
        dst=D/name
        if dst.exists():assert hashlib.sha256(dst.read_bytes()).hexdigest()==sha
        else:dst.write_bytes(b)
        print('VERIFIED',name)
