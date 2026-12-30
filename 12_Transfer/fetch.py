"""Fetch pinned response files to private storage, or verify a pre-existing local copy."""
from pathlib import Path
import argparse, csv, hashlib, os, tempfile, time, urllib.request, urllib.error
HERE=Path(__file__).resolve().parent
PIN={'cross':('JakobFehle/Cross-lingual-Transfer-Strategies-for-ABSA','36d9653a85bfe569f8db61b9a70e9f072e78ccb2'),
     'wild':('JakobFehle/German-ABSA-in-the-Wild','b4b3bc2c89998ef2f35af0969a3cd59c5a12aad5')}
def check(ok,why):
    if not ok:raise ValueError(why)
def check_bytes(data,r):
    check(len(data)==int(r['bytes']),'Length mismatch')
    check(hashlib.sha256(data).hexdigest()==r['sha256'],'SHA-256 mismatch')
    check(hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==r['blob'],'Git object ID mismatch')
def obtain(url,expected):
    request=urllib.request.Request(url,headers={'User-Agent':'ABSA-transfer-reproduction/1.0'})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request,timeout=45) as resp:
                check(resp.geturl()==url,'Redirect refused')
                return resp.read(expected+1)
        except (TimeoutError,urllib.error.URLError):
            if attempt==3:raise
            time.sleep(2**attempt)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory',type=Path)
    ap.add_argument('--verify-only',action='store_true')
    args=ap.parse_args()
    folder=args.directory.resolve()
    check(not folder.is_relative_to(HERE),'Keep inputs outside the distribution directory')
    check(hashlib.sha256((HERE/'frozen.sha256').read_bytes()).hexdigest()=='9566aa1d01aca1322b1d0f487822fefc9dea22f843d5b854f4ffc3e329272427','Unexpected lock')
    for line in (HERE/'frozen.sha256').read_text().splitlines():
        sha,name=line.split('  ')
        check(hashlib.sha256((HERE/name).read_bytes()).hexdigest()==sha,'Changed file '+name)
    with (HERE/'inputs.csv').open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
    check(len(rows)==112,'Expected 112 data inputs')
    fetched=0
    for r in rows:
        key,tail=r['local_path'].split('/',1)
        repo,ref=PIN[key]
        url='https://raw.githubusercontent.com/'+repo+'/'+ref+'/'+tail
        check((r['repository'],r['commit'],r['path'],r['url'])==(repo,ref,tail,url),'Location mismatch')
        dst=(folder/r['local_path']).resolve()
        check(dst.is_relative_to(folder) and dst.name in ['test.json','predictions.json'],'Unapproved path')
        if dst.exists():
            check_bytes(dst.read_bytes(),r)
            continue
        if args.verify_only:raise FileNotFoundError(dst)
        dst.parent.mkdir(parents=True,exist_ok=True)
        data=obtain(url,int(r['bytes']))
        check_bytes(data,r)
        with tempfile.NamedTemporaryFile(dir=dst.parent,delete=False) as tmp:
            tmp.write(data)
        try:os.link(tmp.name,dst)
        finally:Path(tmp.name).unlink(missing_ok=True)
        fetched+=1
    print(f'{len(rows)} verified files, {fetched} fetched, {sum(int(r["bytes"]) for r in rows)} bytes')
if __name__=='__main__':main()
