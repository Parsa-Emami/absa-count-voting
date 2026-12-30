"""Verify raw XML inventories independently and compare aggregate identities."""
from pathlib import Path
from fetch import read
from overlap import key
import argparse,json,csv,hashlib
from collections import Counter

ROOT=Path(__file__).resolve().parent

def check(data,folder):
    with (folder/"freeze.json").open() as f:
        receipt=json.load(f)
    assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest for name,digest in receipt["sha256"].items())
    original=(ROOT/"results"/"original_freeze.json").read_bytes()
    assert hashlib.sha256(original).hexdigest()=="7e71b1e12ad63d80368afe802d61db71925e549e68104d10519b0c2ad1a68519"
    original=json.loads(original)
    reconstructed=(ROOT/"mams.py").read_bytes().replace(b"(lambda v:(v>0).astype(np.int64))",b"(lambda v:v>0)")
    assert hashlib.sha256(reconstructed).hexdigest()==original["sha256"]["mams.py"]
    original["sha256"]["mams.py"]=receipt["sha256"]["mams.py"]
    assert original==receipt
    exclude=json.loads((ROOT/"overlap.json").read_text())
    known=set()
    for split in ("train","val","test"):
        corpus=read(data,split)
        rows=corpus.findall("sentence")
        hashes=[key(s.findtext("text")) for s in rows]
        assert not (known&set(hashes)) and len(set(hashes))==len(rows)
        known.update(hashes)
        labels=[[o.get("category") for o in s.iter("aspectCategory")] for s in rows]
        assert all(len(row)==len(set(row)) for row in labels)
        keep=[row for i,row in enumerate(labels) if i not in exclude[split]["exclude_prior_0based"]]
        assert len(keep)=={"train":3130,"val":396,"test":396}[split]
        print(split,len(rows),"rows,",sum(map(len,labels)),"labels, 0 repeated categories",
              len(keep),"rows retained,",sum(map(len,keep)),"labels retained")
    with (folder/"metrics.csv").open() as f:
        metrics={r["method"]:r for r in csv.DictReader(f)}
    assert len(metrics)==5
    for r in metrics.values():
        assert int(r["sentences"])==len(keep) and int(r["keys"])==len(keep)
        g=sum(map(len,keep))
        assert int(r["opinions"])==g
        hit=int(r["first_tp"])
        pred=int(r["pred_total"])
        extras=int(r["extra_fp"])
        assert hit+int(r["first_fp"])+extras==pred and int(r["extra_tp"])==0
        assert abs(2*hit/(g+pred)-float(r["multi"]))<1e-12
        assert abs(2*hit/(g+pred-extras)-float(r["presence"]))<1e-12
    with (folder/"contrasts.csv").open() as f:
        contrasts=list(csv.DictReader(f))
    assert len(contrasts)==12
    for r in contrasts:
        a,b=metrics[r["first"]],metrics[r["second"]]
        x=r["measure"]
        assert abs(100*(float(a[x])-float(b[x]))-float(r["delta_pp"]))<1e-10
    print("Frozen code digests, five metric rows and twelve descriptive differences checked")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("results",type=Path)
    a=p.parse_args()
    check(a.data,a.results)
