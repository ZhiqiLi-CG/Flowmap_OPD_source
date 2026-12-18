from pathlib import Path
import json,hashlib,concurrent.futures
import gdown
ROOT=Path('checkpoints')
ROOT.mkdir(parents=True,exist_ok=True)
rows=json.loads((Path(__file__).parent/'download_manifest.json').read_text())
def download(r):
 p=ROOT/r['file']
 if not p.exists() or p.stat().st_size!=r['bytes']:
  gdown.download(id=r['drive_id'],output=str(p),resume=True,quiet=True,use_cookies=False)
 assert p.stat().st_size==r['bytes'],str(p)
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 result={**r,'sha256':h.hexdigest(),'path':str(p)}
 print(json.dumps(result),flush=True);return result
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:results=list(ex.map(download,rows))
(ROOT/'verified_downloads.json').write_text(json.dumps(results,indent=2)+'\n')
