"""Download pinned public operator files to a task-selected source directory."""
import hashlib,json,os,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
dest=Path(os.environ.get('TLC_SOURCE_DIR','data/tlc-source'));dest.mkdir(parents=True,exist_ok=True)
manifest=json.loads((ROOT/'data/tlc2025-manifest.json').read_text())
files=[(s['url'],s['sha256'],'uvr-tlc-'+s['url'].split('_')[-1].replace('.parquet','')+'.parquet') for s in manifest['sources']]
files.append((manifest['zone_metadata']['source'],manifest['zone_metadata']['sha256'],'uvr-20261214-taxi_zones.zip'))
for url,digest,name in files:
 p=dest/name
 if not p.exists():
  with urllib.request.urlopen(url,timeout=120) as src,p.open('wb') as dst:
   while block:=src.read(4*1024*1024):dst.write(block)
 assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,p
 print('verified',p,flush=True)
