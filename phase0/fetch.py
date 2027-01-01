from pathlib import Path
import hashlib, time, urllib.request, concurrent.futures, json
import sys

BASE="https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/15m/"
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def fetch(root):
    raw=root/'raw'
    raw.mkdir(exist_ok=True,parents=True)
    def get(url,p):
        if not p.exists():
            for i in range(5):
                try:
                    with urllib.request.urlopen(url,timeout=45) as r:
                        data=r.read()
                    p.write_bytes(data)
                    break
                except Exception:
                    if i==4: raise
                    time.sleep(2**i)
        return p
    def month(m):
        name=f'BTCUSDT-15m-{m}.zip'
        check=get(BASE+name+'.CHECKSUM',raw/(name+'.CHECKSUM')).read_text().split()[0]
        path=get(BASE+name,raw/name)
        assert sha(path)==check,name
        return dict(name=name,sha256=check,verified=True)
    months=['2020-12']+[f'{y}-{m:02}' for y in range(2021,2026) for m in range(1,13)]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        files=list(pool.map(month,months))
    (root/'archives.json').write_text(json.dumps(files,indent=2))
    print(len(files),'verified')
if __name__=='__main__': fetch(Path(sys.argv[1]))
