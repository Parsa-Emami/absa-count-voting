"""Construct the normalized exclusion mask. Requires approved earlier corpora, emits no text."""
from pathlib import Path
from collections import Counter
from xml.etree import ElementTree as ET
from unicodedata import normalize
from hashlib import sha256
import json,argparse

def key(text):
    return "".join(ch for ch in normalize("NFKC",text).casefold() if ch.isalnum())

def root(p):
    data=p.read_bytes()
    if any(tag in data.upper() for tag in (b"<!DOCTYPE",b"<!ENTITY")):
        raise ValueError("DTD or entities")
    return ET.fromstring(data)

def keys_xml(path):
    return [key(s.findtext("text")) for s in root(path).findall(".//sentence")]

def audit(mams,normalized,xml,fehle):
    sources={}
    prior=set()
    digest={}
    def add(group,files,ismarkup=False):
        d=set()
        for f in sorted(files):
            digest[group+"-"+f.parent.name+"-"+f.name if group=="transfer" else group+"-"+f.name]=sha256(f.read_bytes()).hexdigest()
            d.update(keys_xml(f) if ismarkup else (key(json.loads(t)["text"]) for t in f.read_text(encoding="utf-8").splitlines()))
        if not d:
            raise ValueError("Missing files for "+group)
        prior.update(d)
        sources[group]=d
    add("original",normalized.glob("*.jsonl"))
    add("restaurant_xml",[xml/f for f in ("en15train.xml","en15test.xml","en16train.xml","en16test.xml","es16train.xml","es16test.xml")],True)
    add("transfer",[fehle/lang/"test.json" for lang in ("es","cs","fr","nl","ru")])
    train,val,test=[keys_xml(mams/(s+".xml")) for s in ("train","val","test")]
    out={}
    for name,rows in (("train",train),("val",val),("test",test)):
        out[name]={"total":len(rows),"unique":len(set(rows)),"empty":rows.count(""),
                   "shared_with_prior":sum(k in prior for k in rows),"exclude_prior_0based":[i for i,k in enumerate(rows) if k in prior],
                   "source_matches":{source:sum(k in values for k in rows) for source,values in sources.items()}}
    out["val"]["in_train"]=sum(k in set(train) for k in val)
    out["test"]["in_train"]=sum(k in set(train) for k in test)
    out["test"]["in_val"]=sum(k in set(val) for k in test)
    out["test"]["retained"]=sum(bool(k and k not in prior and k not in set(train+val)) for k in test)
    out["digests"]=digest
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("mams","normalized","xml","fehle"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    print(json.dumps(audit(a.mams,a.normalized,a.xml,a.fehle),indent=2))
