"""Independent corpus checks. Emits counts only and never reads model outputs."""
from pathlib import Path
from collections import Counter, defaultdict
from sources import read
import unicodedata
import json
import argparse

def canonical(text):
    return "".join(x for x in unicodedata.normalize("NFKC",text).casefold() if x.isalnum())

def rows(folder,split):
    reviews=read(folder,split).findall("Review")
    assert len({r.attrib["rid"] for r in reviews})==len(reviews)
    records=[]
    for review in reviews:
        rid=review.attrib["rid"]
        for s in review.findall("sentences/sentence"):
            assert s.attrib["id"].rsplit(":",1)[0]==rid
            text=s.findtext("text")
            labels=s.findall("./Opinions/Opinion")
            records.append(dict(rid=rid,sid=s.attrib["id"],text=text,clean=canonical(text),
                                scope=s.get("OutOfScope")!="TRUE",opinions=len(labels),
                                conflict=any(o.attrib["polarity"]=="conflict" for o in labels)))
    assert len(set(r["sid"] for r in records))==len(records)
    assert all(r["scope"] or r["opinions"]==0 for r in records)
    return records

def totals(records):
    return {"rows":len(records),"reviews":len(set(r["rid"] for r in records)),
            "opinions":sum(r["opinions"] for r in records),"no_opinion":sum(r["opinions"]==0 for r in records),
            "out_of_scope":sum(not r["scope"] for r in records),"conflict_rows":sum(r["conflict"] for r in records)}

def audit(folder):
    train=rows(folder,"train")
    test=rows(folder,"test")
    assert not ({r["rid"] for r in train}&{r["rid"] for r in test})
    result={"raw_train":totals(train),"raw_test":totals(test)}
    eligible=[r for r in test if r["scope"]]
    result["in_scope_test"]=totals(eligible)
    for key in ("text","clean"):
        used={r[key] for r in train}
        shared=[r for r in test if r[key] in used]
        result["shared_"+key]=totals(shared)
    denied={r["rid"] for r in shared}
    seqs=defaultdict(list)
    for r in test:
        seqs[r["rid"]].append(r["clean"])
    first={}
    for rid,seq in seqs.items():
        first.setdefault(tuple(seq),rid)
    strict=[r for r in eligible if r["rid"] in set(first.values())-denied]
    result["after_overlap_only"]=totals([r for r in eligible if r["rid"] not in denied])
    result["duplicate_full_reviews"]=len(seqs)-len(first)
    result["strict"]=totals(strict)
    assert result["strict"]["rows"]==646 and result["strict"]["reviews"]==213
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--fehle-test",type=Path,help="Optional original Spanish Fehle JSONL labels")
    args=parser.parse_args()
    print(json.dumps(audit(args.folder),indent=2))
    if args.fehle_test is not None:
        source=[json.loads(line) for line in args.fehle_test.read_text(encoding="utf8").splitlines()]
        xml=[r for r in rows(args.folder,"test") if r["opinions"]]
        assert len(source)==len(xml)
        assert all(d["id"]==s["sid"] and d["text"]==s["text"] for d,s in zip(source,xml))
        print("Matched Fehle IDs and original texts in order",len(source))
