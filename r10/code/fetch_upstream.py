"""Retrieve exact upstream architecture files; never publishes them."""
from pathlib import Path
from urllib.request import urlopen
import hashlib
P=Path(__file__).resolve().parents[1]/'vendor';P.mkdir(exist_ok=True)
SOURCES={
 'STAEformer.py':('https://raw.githubusercontent.com/XDZhelheim/STAEformer/fc49d39b2f1a8e3cf37b6289d7240680e1690f3f/model/STAEformer.py','fb2292ae1a1259131fafb16392c6b76097d16bc7fb1c36c6d3ce97ebe7be76c7'),
 'model.py':('https://raw.githubusercontent.com/nnzhan/Graph-WaveNet/6b162e80c59a1d494809252eca055cff93dc66b1/model.py','f357319260657716c18916d691d31179e2380dcb882b9c41556c9a55912f1059')}
for n,(url,sha) in SOURCES.items():
    b=urlopen(url,timeout=60).read()
    assert hashlib.sha256(b).hexdigest()==sha,n
    (P/n).write_bytes(b);print(n,sha)
