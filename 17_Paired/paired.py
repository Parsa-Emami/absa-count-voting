#!/usr/bin/env python3
"""Pinned local paired ABSA experiment. Run with --help. All paths are private."""
import argparse
import os
import hashlib
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import (FAMILIES, FIXED, HERE, SEEDS, TASKS, adapter_files, approval, digest, disjoint,
                  dumps, frozen, jobname, labels, lines, load_rows, names, plan,
                  rate, read, require, snapshot, store, string)


def fake():
    """A closed set of invented demonstrations, intentionally tiny."""
    raw = [
        ("Der Nimbuszug war pünktlich.", [("Nimbuszug", "zeit", "positiv")]),
        ("Sitz und Bank waren unbequem.", [("Sitz", "komfort", "negativ"),
                                             ("Bank", "komfort", "negativ")]),
        ("Kein Kommentar zum Flugbus.", []),
        ("Zu spät, aber gemütlich.", [("NULL", "zeit", "negativ"), ("NULL", "komfort", "positiv")]),
        ("Mein Wolkensitz ist bequem.", [("Wolkensitz", "komfort", "positiv")]),
        ("Unpünktlich.", [("NULL", "zeit", "negativ")]),
        ("Der Mondbus kam zeitig.", [("Mondbus", "zeit", "positiv")]),
        ("Der Sessel war hart.", [("Sessel", "komfort", "negativ")]),
        ("Hier beginnt der Testweg.", []),
    ]
    rows = [dict(id=str(i), group=f"g{i}", text=x,
                 opinions=[dict(target=t, category=c, polarity=p) for t, c, p in a])
            for i, (x, a) in enumerate(raw)]
    return {"train": rows[:4], "dev": rows[4:6], "test": rows[6:]}


def fixtures(root):
    root.mkdir(parents=True, exist_ok=False)
    for split, rows in fake().items():
        store(root / f"{split}.jsonl", rows, lines=True)
    record = dict(corpus="invented-smoke", reviewer="synthetic fixture generator",
                  decision_date="2026-12-30", dataset_version="fictional-v1",
                  license_basis="Original toy examples provided with this analysis",
                  platform_material=False, platform_applicability="Fictional examples only",
                  privacy_and_retention="Keep the synthetic run private",
                  model_terms_basis="Operator affirms authorized local access by supplying --models-authorized",
                  fine_tuning_both_models=True, local_inference=True, local_storage=True,
                  model_access_authorized=False, applicable_restrictions_resolved=True)
    store(root / "approval.json", record)


def verify_fake(data, splits):
    for k in splits:
        require(list(lines(data / f"{k}.jsonl")) == fake()[k], "smoke fixture changed")


def training_inputs(data):
    paths = [data / f"{k}.jsonl" for k in ("train", "dev")]
    train, dev = [load_rows(p) for p in paths]
    disjoint(train, dev)
    return train, dev, [digest(p) for p in paths]


def init(args):
    data, work = args.data, args.work
    require(not work.exists(), "use a fresh run directory")
    require(args.models_authorized, "confirm authorized local access and fine-tuning for both models")
    require(args.smoke == (args.corpus == "invented-smoke"), "incorrect scope for smoke fixture")
    if args.smoke:
        verify_fake(data, ("train", "dev"))
    submitted = read(args.approval)
    if args.smoke:
        submitted["model_access_authorized"] = bool(args.models_authorized)
    else:
        require(submitted.get("dataset_version") != "fictional-v1", "supply a real review record")
    record = approval(submitted, string(args.corpus))
    train, dev, hashes = training_inputs(data)
    models = {m: snapshot(getattr(args, m), m) for m in FAMILIES}
    config = dict(FIXED, corpus=args.corpus, smoke=args.smoke, models=models, mode=args.mode,
                  splits=hashes, code=frozen(), vocab=labels(train), usd_hour=rate(args.usd_hour),
                  train_n=len(train), dev_n=len(dev), jobs=names(), seeds=list(SEEDS))
    if args.smoke:
        config.update(epochs=1, jobs=[jobname(m, SEEDS[0], t) for t in TASKS for m in FAMILIES],
                      seeds=[SEEDS[0]], max_new=64)
    work.mkdir(parents=True, exist_ok=False)
    store(work / "approval.json", record)
    config["rights"] = digest(work / "approval.json")
    store(work / "plan.json", config)
    store(work / "plan.lock", digest(work / "plan.json"))
    print("Plan locked", read(work / "plan.lock"), len(config["jobs"]), "jobs")


def jobs(work, phase, data=None, only=None):
    cfg = plan(work)
    if phase == "fit":
        require(not (work / "fit.lock").exists(), "fit stage closed")
        require(training_inputs(data)[2] == cfg["splits"], "input drift")
    else:
        require((work / "fit.lock").exists(), "seal all fits first")
        require(not (work / "predict.lock").exists(), "prediction stage closed")
    require(not only or only in cfg["jobs"], "unknown job")
    for job in ([only] if only else cfg["jobs"]):
        out = work / phase / job
        if (out / "receipt.json").exists():
            print("Already present, checked again at sealing", job)
            continue
        require(not out.exists(), f"partial run, retain and move before retrying {out}")
        print(phase, job, flush=True)
        argv = [sys.executable, "-I", str(HERE / "worker.py"), phase, str(work), job]
        if phase == "fit":
            argv.append(str(data))
        subprocess.run(argv, check=True)


def receipts(work, phase, cfg):
    hashes, hw = {}, None
    for job in cfg["jobs"]:
        out = work / phase / job
        meta = out / "receipt.json"
        r = read(meta)
        require(r["job"] == job and r["phase"] == phase and
                r["plan"] == digest(work / "plan.json"), "receipt mismatch")
        hw = r["platform"] if hw is None else hw
        require(r["platform"] == hw, "hardware/software drift")
        if phase == "fit":
            expected = adapter_files(out, cfg["epochs"])
            train = [t for t in r["stages"] if t["stage"] == "train"]
            dev = [t for t in r["stages"] if t["stage"] == "dev"]
            require(len(train) == len(dev) == cfg["epochs"], "missing epoch")
            require(all(t["samples"] == cfg["train_n"] for t in train), "wrong training exposure")
            require(all(t["samples"] == cfg["dev_n"] for t in dev), "wrong validation exposure")
        else:
            expected = {"predictions.jsonl": digest(out / "predictions.jsonl")}
            require(hw == read(work / "fit" / job / "receipt.json")["platform"], "hardware drift")
        require(expected == r["files"], f"changed outputs for {job}")
        hashes[job] = digest(meta)
    return hashes


def seal(data, work):
    cfg = plan(work)
    hashes = receipts(work, "fit", cfg)
    train, dev, hashes_data = training_inputs(data)
    require(hashes_data == cfg["splits"], "changed fitting inputs")
    if cfg["smoke"]:
        verify_fake(data, ("test",))
    # Only now open the test file. Never pass annotations to prediction workers.
    test = load_rows(data / "test.jsonl", with_gold=False)
    disjoint(train, dev, test)
    test.sort(key=lambda r: hashlib.sha256(("20261230:" + r["id"]).encode()).digest())
    store(work / "blind.jsonl", test, lines=True)
    store(work / "fit.lock", dict(jobs=hashes, blind=digest(work / "blind.jsonl"),
                                  test=digest(data / "test.jsonl")))
    print("Sealed all fits and exported", len(test), "unlabeled inputs")


def protect(work):
    cfg = plan(work)
    lock = read(work / "fit.lock")
    require(lock["jobs"] == receipts(work, "fit", cfg), "changed fits")
    require(lock["blind"] == digest(work / "blind.jsonl"), "changed blind records")
    store(work / "predict.lock", dict(fit=digest(work / "fit.lock"),
                                       jobs=receipts(work, "predict", cfg)))
    print("Sealed predictions", digest(work / "predict.lock"))


def score(data, work, target):
    from analysis import report
    cfg = plan(work)
    lock = read(work / "predict.lock")
    require(lock["fit"] == digest(work / "fit.lock"), "fit lock drift")
    first = read(work / "fit.lock")
    require(first["jobs"] == receipts(work, "fit", cfg), "fit contents drift")
    require(lock["jobs"] == receipts(work, "predict", cfg), "prediction receipt drift")
    require(digest(data / "test.jsonl") == first["test"], "held-out inputs changed")
    require(digest(work / "blind.jsonl") == first["blind"], "blinded inputs changed")
    test = {r["id"]: r for r in load_rows(data / "test.jsonl")}
    ordered = [test[r["id"]] for r in lines(work / "blind.jsonl")]
    require(len(ordered) == len(test), "test length drift")
    report(work, cfg, ordered, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="step", required=True)
    for name in ("examples", "check", "init", "fit", "seal", "predict", "protect", "score"):
        p = cmds.add_parser(name)
        if name not in ("predict", "protect"):
            p.add_argument("data", type=Path)
        if name not in ("examples", "check"):
            p.add_argument("work", type=Path)
        if name == "score":
            p.add_argument("target", type=Path)
        if name in ("fit", "predict"):
            p.add_argument("--job")
        if name == "init":
            for m in FAMILIES:
                p.add_argument("--" + m, type=Path, required=True,
                               help=f"authorized local snapshot of {FAMILIES[m]}")
            p.add_argument("--mode", choices=("nf4", "bf16"), default="nf4")
            p.add_argument("--smoke", action="store_true")
            p.add_argument("--corpus", required=True)
            p.add_argument("--approval", required=True, type=Path)
            p.add_argument("--usd-hour", required=True, type=float)
            p.add_argument("--models-authorized", action="store_true")
    a = parser.parse_args()
    if a.step == "examples":
        fixtures(a.data)
    elif a.step == "check":
        train, dev, hashes = training_inputs(a.data)
        print(dumps(dict(train=len(train), dev=len(dev), hashes=hashes,
                         label_sizes=list(map(len, labels(train))))))
    elif a.step == "init":
        init(a)
    elif a.step == "fit":
        jobs(a.work, "fit", a.data, a.job)
    elif a.step == "seal":
        seal(a.data, a.work)
    elif a.step == "predict":
        jobs(a.work, "predict", only=a.job)
    elif a.step == "protect":
        protect(a.work)
    elif a.step == "score":
        score(a.data, a.work, a.target)


if __name__ == "__main__":
    os.umask(0o077)
    main()
