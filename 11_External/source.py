"""Materialize and verify pinned public research inputs. Bring your own access rights."""
from pathlib import Path
import json,hashlib,ast,unicodedata,re,sys
from urllib.request import urlopen
H=Path(__file__).resolve().parent
rev="dadb0ccd55aa6a7e5de1b38ecaa059e64417c37e"
base='https://raw.githubusercontent.com/swaggy66/M-ABSA/'+rev+'/'
dom='coursera food hotel laptop phone sight'.split()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def inputs(root,fetch=False):
    for r in json.loads((H/'source_manifest.json').read_text()):
        p=root/r['path']
        if fetch and not p.exists():
            p.parent.mkdir(exist_ok=True,parents=True)
            data=urlopen(base+r['path'],timeout=90).read()
            if hashlib.sha256(data).hexdigest()!=r['sha256']:raise ValueError(p)
            p.write_bytes(data)
        if digest(p)!=r['sha256']:raise ValueError(p)
def key(t):return ''.join(c for c in unicodedata.normalize('NFKC',t).casefold() if c.isalnum())
def norm(t):return ' '.join(unicodedata.normalize('NFKC',t).casefold().split())
def parse(v):
    try:a=ast.literal_eval(v)
    except (SyntaxError,ValueError):
        # Malformed quotation marks in translated targets. Use only the two final fields.
        assert v.startswith("[[") and v.endswith("]]")
        a=[]
        for block in re.split(r"\]\s*,\s*\[",v[2:-2]):
            t,c,p=block.rsplit(", '",2)
            a.append([t.strip("' "),c.rstrip("'"),p.rstrip("'")])
    assert isinstance(a,list)
    for z in a:
        assert len(z)==3 and all(isinstance(x,str) for x in z)
    return [(norm(t),norm(c),{'neg':'negative','pos':'positive','neu':'neutral'}.get(norm(p),norm(p))) for t,c,p in a]
def read(root,d,l,s,labels):
    rows=[]
    for line in (root/f'data/{d}/{l}/{s}.txt').read_text().splitlines():
        if not line.strip():continue
        x,y=line.rsplit('####',1)
        rows.append((x,parse(y.strip()) if labels else None))
    return rows
def split(root,d,l,gold=False):
    a=read(root,d,l,'train',True)
    b=read(root,d,l,'dev',True)
    c=read(root,d,l,'test',gold)
    known={key(x) for x,y in a}
    dev=[r for r in b if key(r[0]) and key(r[0]) not in known]
    avoid={key(x) for x,y in b}|known
    cut=json.loads((H/'overlap.json').read_text())[d+'_'+l]['exclude_positions_0based']
    test=[(x,y) for i,(x,y) in enumerate(c) if key(x) and key(x) not in avoid and i not in cut]
    return a,dev,test
if __name__=='__main__':
    if sys.argv[1]=='get':inputs(Path(sys.argv[2]),True)
    elif sys.argv[1]=='audit':
        root=Path(sys.argv[2]);inputs(root)
        prior={key(json.loads(l)['text']) for f in Path(sys.argv[3]).glob('*.jsonl') for l in f.read_text().splitlines()}
        assert len(prior)>4000
        out={}
        for d in dom:
            for l in ['en','de']:
                a,b,c=[list(map(lambda r:key(r[0]),read(root,d,l,s,False))) for s in ['train','dev','test']]
                pn=[i for i,x in enumerate(c) if x and x in prior]
                out[d+'_'+l]=dict(train=len(a),dev=len(b),test=len(c),dev_train=sum(x in set(a) or not x for x in b),test_train=sum(x in set(a) for x in c),test_dev=sum(x in set(b) for x in c),test_prior=len(pn),exclude_positions_0based=pn,retained=sum(bool(x and x not in set(a+b) and x not in prior) for x in c))
        print(json.dumps(out,indent=1))
