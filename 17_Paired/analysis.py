"""Aggregate count and set scoring, fixed-seed inference, and equal-budget replay."""
import csv
import math
from collections import Counter
import numpy as np
from core import FAMILIES, TASKS, clustered, digest, jobname, known_job, lines, majority, parse, read, require, store


def table(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def data(work, job, ids):
    folder = work / "predict" / job
    task = known_job(job)[2]
    rows = list(lines(folder / "predictions.jsonl"))
    require([r["id"] for r in rows] == ids, "mismatched prediction identities or order")
    records = []
    for r in rows:
        pairs, valid = parse(r["response"], task)
        require(valid == r["valid"], "decoder changed")
        require(math.isfinite(r["seconds"]) and r["seconds"] > 0, "invalid service time")
        records.append(pairs)
    jobs = [read(work / phase / job / "receipt.json") for phase in ("fit", "predict")]
    stages = [s for rec in jobs for s in rec["stages"]]
    train = [s for s in stages if s["stage"] == "train"]
    gen, = [s for s in stages if s["stage"] == "generate"]
    secs = sum(x["seconds"] for x in jobs)
    times = np.array([r["seconds"] for r in rows])
    require(secs >= times.sum() and gen["samples"] == len(records), "service timing mismatch")
    metrics = dict(job=job, total_seconds=secs, fit_worker_seconds=jobs[0]["seconds"],
                   test_worker_seconds=jobs[1]["seconds"], estimated_usd=sum(x["estimated_usd"] for x in jobs),
                   train_seconds=sum(s["seconds"] for s in train),
                   train_prompt_tokens=sum(s["prompt_tokens"] for s in train),
                   train_response_tokens=sum(s["target_tokens"] for s in train),
                   updates=sum(s["optimizer_steps"] for s in train), inference_seconds=gen["seconds"],
                   prompt_tokens=gen["prompt_tokens"], generated_tokens=gen["generated_tokens"],
                   seconds_p50=np.median(times), seconds_p95=np.quantile(times, .95),
                   invalid=gen["invalid"], missing_eos=gen["missing_eos"],
                   peak_allocated_bytes=max(s["allocated_peak_bytes"] for s in stages),
                   peak_reserved_bytes=max(s["reserved_peak_bytes"] for s in stages))
    return dict(category=[Counter(z[0] for z in row) for row in records],
                pair=[Counter(row) for row in records], stats=metrics, timing=times)


def score_counts(pred, gold, binary):
    rows = []
    for p, g in zip(pred, gold, strict=True):
        if binary:
            rows.append((2 * len(p.keys() & g.keys()), len(p) + len(g)))
        else:
            rows.append((2 * (p & g).total(), p.total() + g.total()))
    return np.array(rows, dtype=np.int64)


def f1(totals):
    a, b = totals[..., 0], totals[..., 1]
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)


def grouped(v, groups):
    result = np.zeros((max(groups)+1, *v.shape[1:]), dtype=np.int64)
    np.add.at(result, groups, v)
    return result


def compare(a, b, seed, samples=10000, swaps=100000):
    """Shape is groups x fixed seeds x [2TP, P+G]. All seeds move together."""
    rng, perm = [np.random.default_rng(k) for k in np.random.SeedSequence(seed).spawn(2)]
    n = len(a)
    left, right = a.sum(0), b.sum(0)
    def diff(x, y):
        return (f1(x) - f1(y)).mean(axis=-1)
    delta = diff(left, right)
    both = np.concatenate((a, b), axis=1).reshape(n, -1).astype(float)
    draws = []
    for i in range(0, samples, 256):
        count = min(256, samples-i)
        ids = rng.integers(0, n, (count, n))
        w = np.zeros((count, n))
        np.add.at(w, (np.arange(count)[:, None], ids), 1)
        x, y = np.split((w @ both).reshape(count, -1, 2), 2, axis=1)
        draws.extend(diff(x, y))
    lo, hi = np.quantile(draws, [.025, .975])
    d = a - b
    d = d[np.any(d != 0, axis=(1, 2))]
    h = len(d)
    exact = h <= 16
    reps = 2 ** h if exact else swaps
    extreme = 0
    for i in range(0, reps, 512):
        k = min(512, reps-i)
        bits = (((np.arange(i, i+k)[:, None] >> np.arange(h)) & 1)
                if exact else perm.integers(0, 2, size=(k, h)))
        change = (bits.astype(float) @ d.reshape(h, np.prod(d.shape[1:])).astype(float))
        change = change.reshape(k, *left.shape)
        extreme += int((np.abs(diff(left-change, right+change)) >= abs(delta)-1e-14).sum())
    return dict(delta=float(delta), low=lo, high=hi, clusters=n, informative=h,
                swaps=reps, exact=exact, extreme=extreme,
                p=extreme/reps if exact else (extreme+1)/(reps+1))


def holm(rows):
    last = 0.
    for i, r in enumerate(sorted(rows, key=lambda t: t["p"])):
        last = min(1., max(last, (len(rows)-i)*r["p"]))
        r["holm"] = last


def controls(m, i, seeds):
    return {"cross": [jobname(m, seeds[i], t) for t in TASKS],
            "same": [jobname(m, seeds[(i+h) % len(seeds)], "acd") for h in range(3)]}


def prefix(times, fixed, cap):
    if fixed > cap:
        return 0
    elapsed = fixed + np.cumsum(times)
    return int(np.searchsorted(elapsed, cap + 1e-10*max(cap, 1), side="right"))


def budget(left, right, gold, hourly):
    """Simulate a serial service deadline. Any uncovered example receives the empty prediction."""
    out = []
    for policy in ("warm_inference", "full_workers"):
        def measure(system):
            times, seconds = system["timing"], system["seconds"]
            fixed = 0 if policy == "warm_inference" else max(0, seconds - times.sum())
            return times, fixed, float(fixed + times.sum())
        a, b = measure(left), measure(right)
        cap = min(a[2], b[2])
        row = dict(policy=policy, seconds_A=a[2], seconds_B=b[2], cap_seconds=cap,
                   cap_estimated_usd=cap * hourly / 3600, within_5pct=max(a[2], b[2]) <= 1.05*cap)
        for side, system, (costs, fixed, _) in zip(("A", "B"), (left, right), (a, b)):
            k = prefix(costs, fixed, cap)
            pred = system["pred"][:k] + [Counter()] * (len(gold) - k)
            row["served_"+side] = k
            row["fixed_over_cap_"+side] = fixed > cap
            row["set_f1_"+side] = f1(score_counts(pred, gold, True).sum(0)).item()
        row["delta"] = row["set_f1_A"] - row["set_f1_B"]
        out.append(row)
    return out


def report(work, cfg, test, target):
    ids = [r["id"] for r in test]
    groups = clustered(test)
    gold = [Counter(c for _, c, p in r["opinions"]) for r in test]
    gold_pair = [Counter((c, p) for _, c, p in r["opinions"]) for r in test]
    jobs = {name: data(work, name, ids) for name in cfg["jobs"]}
    seeds = cfg["seeds"]
    scores, aggregate, comparisons, deadlines = [], {}, [], []

    def record(seed, name, p, reference):
        set_f = score_counts(p, reference, True)
        counts = score_counts(p, reference, False)
        scores.append(dict(seed=seed, system=name, rows=len(p), predicted=sum(x.total() for x in p),
                          set_f1=f1(set_f.sum(0)).item(), multiset_f1=f1(counts.sum(0)).item()))
        return set_f

    for i, seed in enumerate(seeds):
        for m in FAMILIES:
            for task in TASKS:
                pred = jobs[jobname(m, seed, task)]
                record(seed, f"{m}_{task}_to_category", pred["category"], gold)
                if task != "acd":
                    record(seed, f"{m}_{task}_to_pair", pred["pair"], gold_pair)
            for name, keys in controls(m, i, seeds).items():
                if name == "same" and cfg["smoke"]:
                    continue
                tag = f"{m}_{name}"
                systems = [jobs[k] for k in keys]
                p = [majority(row) for row in zip(*(s["category"] for s in systems), strict=True)]
                units = record(seed, tag, p, gold)
                aggregate.setdefault(tag, []).append(dict(pred=p, units=units,
                    timing=sum(s["timing"] for s in systems),
                    seconds=sum(s["stats"]["total_seconds"] for s in systems)))
    means = [dict(system=tag, set_f1=np.mean([x["set_f1"] for x in scores if x["system"] == tag]),
                  multiset_f1=np.mean([x["multiset_f1"] for x in scores if x["system"] == tag]))
             for tag in sorted({x["system"] for x in scores})]
    target.mkdir(parents=True, exist_ok=False)
    table(target / "system_scores.csv", scores)
    table(target / "means.csv", means)
    table(target / "resources.csv", [x["stats"] for x in jobs.values()])
    table(target / "stages.csv", [dict(job=job, phase=phase, **stage) for job in cfg["jobs"]
          for phase in ("fit", "predict")
          for stage in read(work / phase / job / "receipt.json")["stages"]])
    if not cfg["smoke"]:
        pairs = [("gemma_cross", "gemma_same"), ("llama_cross", "llama_same"),
                 ("gemma_cross", "llama_cross")]
        for i, (a, b) in enumerate(pairs):
            def units(x):
                return grouped(np.stack([r["units"] for r in aggregate[x]], axis=1), groups)
            comparisons.append(dict(A=a, B=b, **compare(units(a), units(b), 20261230+i)))
            for s, x, y in zip(seeds, aggregate[a], aggregate[b], strict=True):
                deadlines.extend(dict(A=a, B=b, seed=s, **r) for r in budget(x, y, gold, cfg["usd_hour"]))
        holm(comparisons)
        table(target / "contrasts.csv", comparisons)
        table(target / "budget_replay.csv", deadlines)
    store(target / "summary.json", dict(status="SYNTHETIC_SMOKE_ONLY" if cfg["smoke"] else "LOCAL_PAIRED",
          corpus=cfg["corpus"], usd_hour=cfg["usd_hour"], mode=cfg["mode"], rows=len(test), groups=max(groups)+1,
          plan=digest(work / "plan.json"), locked_predictions=digest(work / "predict.lock"),
          total_worker_seconds=sum(j["stats"]["total_seconds"] for j in jobs.values()),
          total_estimated_usd=sum(j["stats"]["estimated_usd"] for j in jobs.values()),
          revisions={k: v["revision"] for k, v in cfg["models"].items()},
          software_and_hardware=read(work / "fit" / cfg["jobs"][0] / "receipt.json")["platform"]))
