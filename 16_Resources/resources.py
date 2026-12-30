"""Recompute archival resource summaries without running any models."""
from pathlib import Path
from urllib.request import urlopen
from statistics import median
from itertools import product
from collections import defaultdict
import argparse,csv,json,hashlib,math

ROOT=Path(__file__).resolve().parent
CROSS="JakobFehle/Cross-lingual-Transfer-Strategies-for-ABSA"
WILD="JakobFehle/German-ABSA-in-the-Wild"
SOURCE={CROSS:"cross",WILD:"wild"}
MODELS={"cross":"google/gemma-3-4b-it","wild":"meta-llama/Llama-3.1-8B"}
BASIC={"model_name","task","data_setting","per_device_train_batch_size","learning_rate","num_train_epochs","temperature","seed","top_k","top_p"}
EXTRA={"cross":{"lang","lang_setting","train_runtime","max_new_tokens"},
       "wild":{"dataset","gradient_accumulation_steps","eval_type","lr_scheduler_type","used_memory","used_memory_for_lora","max_tokens","training_time","eval_time"}}
DSETS={"cross":{"cs","es","fr","nl","ru"},"wild":{"inclusion","transport"}}
SEEDS=(5,10,15,20,25)
TASKS=("acd","acsa","tasd")

def seconds(value):
    h,m,s=value.split(":")
    if not (0<=int(m)<60 and 0<=float(s)<60):
        raise ValueError("Invalid timedelta")
    return 3600*int(h)+60*int(m)+float(s)

def checked(data,r):
    obj=b"blob "+str(len(data)).encode()+b"\0"+data
    if hashlib.sha256(data).hexdigest()!=r["digest"] or hashlib.sha1(obj).hexdigest()!=r["sha"]:
        raise ValueError("Archived metadata mismatch")
    return json.loads(data)

def resource(r,cache,download=False,predictions=None):
    tag=SOURCE[r["repo"]]
    filepath=Path(r["path"])
    if filepath.is_absolute() or ".." in filepath.parts or filepath.name!="config.json":
        raise ValueError("Invalid config path")
    p=cache/tag/filepath
    if not p.exists() and download:
        url=f'https://raw.githubusercontent.com/{r["repo"]}/{r["commit"]}/{r["path"]}'
        with urlopen(url,timeout=60) as stream:
            data=stream.read(16_384)
        checked(data,r)
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open("xb") as out:
            out.write(data)
    d=checked(p.read_bytes(),r)
    assert set(d)==BASIC|EXTRA[tag]
    panel=d.get("dataset",d.get("lang"))
    fn=filepath.parent.name
    assert panel in DSETS[tag] and d["model_name"]==MODELS[tag]
    assert d["per_device_train_batch_size"]==16 and d["data_setting"]=="orig"
    assert d["learning_rate"]==.0002 and d["temperature"]==0
    marker="orig_test_orig-o" if tag=="cross" else "test_orig-o"
    expected=f'{d["task"]}_{panel}_{marker}_0.0002_16_{d["num_train_epochs"]}_{d["seed"]}'
    assert fn==expected
    n=int(r["prediction_rows"])
    if predictions:
        pp=predictions/tag/filepath.with_name("predictions.json")
        payload=pp.read_bytes()
        assert hashlib.sha256(payload).hexdigest()==r["prediction_digest"]
        records=json.loads(payload)
        assert set(records)=={"test"} and len(records["test"])==n
        assert all(set(row)=={"predictions","gold_labels"} for row in records["test"])
    if tag=="cross":
        assert d["lang_setting"]=="orig"
        train=float(d["train_runtime"])
    else:
        assert d["eval_type"]=="test" and d["gradient_accumulation_steps"]==1
        train=seconds(d["training_time"])
    assert train>0 and math.isfinite(train)
    return dict(archive=tag,model=d["model_name"],panel=panel,task=d["task"],seed=d["seed"],
                epochs=d["num_train_epochs"],batch_size=d["per_device_train_batch_size"],records=n,
                output_token_limit=d.get("max_new_tokens",d.get("max_tokens")),train_seconds=train,
                generation_loop_seconds=d.get("eval_time",""),peak_reserved_GiB=d.get("used_memory",""),
                reserved_peak_increase_GiB=d.get("used_memory_for_lora",""),config_blob=r["sha"])

def aggregate(tag,panel,task,items):
    out=dict(archive=tag,panel=panel,task=task,runs=len(items),records=sum(r["records"] for r in items))
    for k in ("train_seconds","generation_loop_seconds","peak_reserved_GiB","reserved_peak_increase_GiB"):
        a=[r[k] for r in items if r[k]!=""]
        if k.endswith("seconds"):
            out[k.replace("seconds","sum_hours")]=sum(a)/3600 if a else ""
        for name,fn in [("min",min),("median",median),("max",max)]:
            out[name+"_"+k]=fn(a) if a else ""
        if k=="generation_loop_seconds":
            out["loop_seconds_per_record_pooled"]=sum(a)/out["records"] if a else ""
    return out

def write(path,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("cache",type=Path)
    a.add_argument("output",type=Path)
    a.add_argument("--fetch-configs",action="store_true",help="Retrieve approved small JSON configs only")
    a.add_argument("--predictions",type=Path,help="Optional local transfer input root for verifying row counts")
    args=a.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    with (ROOT/"config_pins.csv").open() as f:
        pins=list(csv.DictReader(f))
    runs=[resource(p,args.cache,args.fetch_configs,args.predictions) for p in pins]
    expected={(t,r,k,s) for t,panels in DSETS.items() for r,k,s in product(panels,TASKS,SEEDS)}
    observed={(r["archive"],r["panel"],r["task"],r["seed"]) for r in runs}
    assert observed==expected and len(runs)==len(expected)==105
    group=defaultdict(list)
    for run in runs:
        for panel,task in product([run["panel"],"ALL"],[run["task"],"ALL"]):
            group[run["archive"],panel,task].append(run)
    summary=[aggregate(*key,items) for key,items in sorted(group.items())]
    write(args.output/"archived_runs.csv",runs)
    write(args.output/"archive_summary.csv",summary)
    for r in summary:
        if r["panel"]==r["task"]=="ALL":
            print(r)

if __name__=="__main__":
    main()
