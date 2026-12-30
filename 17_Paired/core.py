"""Pure data, protocol, provenance and file operations. No model or network access."""
import hashlib
import json
import math
import os
import re
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAMILIES = {"gemma": "google/gemma-3-4b-it", "llama": "meta-llama/Llama-3.1-8B"}
TASKS = ("acd", "acsa", "tasd")
SEEDS = (5, 10, 15, 20, 25)
JOBS = [(m, s, t) for i, s in enumerate(SEEDS) for j, t in enumerate(TASKS)
        for m in (list(FAMILIES) if (i+j) % 2 == 0 else list(reversed(FAMILIES)))]
FIXED = dict(epochs=4, rank=16, alpha=32, dropout=0.05, lr=0.0002,
             max_length=2048, max_new=256, accumulation=16, max_grad_norm=0.3)
LOCKED = ("core.py", "paired.py", "worker.py", "analysis.py", "protocol.md", "requirements.txt")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def dumps(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).replace("<", r"\u003c")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def frozen():
    return {name: digest(HERE / name) for name in LOCKED}


def store(path, obj, lines=False):
    path = Path(path)
    require(not path.exists(), f"Refusing overwrite of {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    piece = path.with_suffix(path.suffix + ".tmp")
    with piece.open("x", encoding="utf-8") as f:
        for r in (obj if lines else [obj]):
            f.write(dumps(r) + "\n")
    os.replace(piece, path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def lines(path):
    with Path(path).open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            require(bool(line.strip()), f"blank line {path}:{i}")
            yield json.loads(line)


def key(x):
    return "".join(c for c in unicodedata.normalize("NFKC", x).casefold() if c.isalnum())


def string(x):
    require(isinstance(x, str) and x.strip(), "expected nonempty string")
    return x


def norm(x):
    return " ".join(unicodedata.normalize("NFKC", string(x)).casefold().split())


def identity(x):
    require(type(x) in (int, str), "expected string or integer identity")
    return string(str(x))


def load_rows(path, with_gold=True):
    result = []
    ids = set()
    for obj in lines(path):
        row = {"id": identity(obj["id"]), "group": identity(obj["group"]),
               "text": string(obj["text"])}
        require(row["id"] not in ids, "duplicate id within split")
        ids.add(row["id"])
        require(key(row["text"]), "empty normalized text")
        if with_gold:
            require(isinstance(obj["opinions"], list), "opinions must be a list")
            row["opinions"] = [(string(a["target"]) if a["target"] is not None else "NULL",
                                norm(a["category"]), norm(a["polarity"])) for a in obj["opinions"]]
        result.append(row)
    require(result, f"empty split {path}")
    return result


def disjoint(*splits):
    for field in ("id", "group", "text"):
        seen = set()
        for split in splits:
            values = {(key(r[field]) if field == "text" else r[field]) for r in split}
            require(values.isdisjoint(seen), f"cross-split {field} overlap")
            seen |= values


def labels(rows):
    pairs = {(c, p) for r in rows for _, c, p in r["opinions"]}
    require(pairs, "empty training label space")
    return [sorted({c for c, _ in pairs}), sorted({p for _, p in pairs})]


def prompt(row, task, vocab):
    fmt = {"acd": "[Kategorie]", "acsa": "[Kategorie,Polarität]",
           "tasd": "[Zielausdruck,Kategorie,Polarität]"}[task]
    pols = "" if task == "acd" else "\nPolaritäten: " + dumps(vocab[1])
    target = ' Implizite Ziele als "NULL" angeben.' if task == "tasd" else ""
    return ("Analysiere den Text. Antworte ausschließlich mit einem JSON-Array. "
            "Pro Meinung ein Array " + fmt + " mit Zeichenketten. Wiederholungen beibehalten. "
            "Ohne Meinungen: []." + target + "\nKategorien: " + dumps(vocab[0]) + pols +
            "\nText: " + dumps(row["text"]) + "\nAntwort:\n")


def answer(row, task):
    def project(a):
        return {"acd": a[1:2], "acsa": a[1:], "tasd": a}[task]
    return dumps(sorted(project(a) for a in row["opinions"]))


def parse(raw, task):
    size = {"acd": 1, "acsa": 2, "tasd": 3}[task]
    try:
        pred = json.loads(raw)
        require(isinstance(pred, list), "array expected")
        out = []
        for a in pred:
            require(isinstance(a, list) and len(a) == size, "invalid tuple")
            for value in a:
                string(value)
            out.append(tuple(norm(v) for v in (a[1:] if size == 3 else a)))
        return out, True
    except (ValueError, TypeError, RecursionError):
        return [], False


def encode(tokenizer, row, task, vocab, config, train):
    prefix = [tokenizer.bos_token_id] + tokenizer.encode(prompt(row, task, vocab),
                                                        add_special_tokens=False)
    require(len(prefix) + config["max_new"] <= config["max_length"],
            "prompt over limit, no test row is silently discarded")
    if not train:
        return prefix
    response = tokenizer.encode(answer(row, task), add_special_tokens=False) + [tokenizer.eos_token_id]
    require(len(response) <= config["max_new"], "target exceeds generation cap")
    return prefix + response, [-100] * len(prefix) + response


def majority(counts):
    require(len(counts) == 3, "three streams required")
    a, b, c = counts
    return (a & b) | (b & c) | (a & c)


def jobname(m, s, t):
    return f"{m}_{s}_{t}"


def names():
    return [jobname(*j) for j in JOBS]


def known_job(name):
    require(name in names(), "unknown job")
    return JOBS[names().index(name)]


def snapshot(path, family):
    """Require an authorized, immutable local HF cache snapshot layout."""
    path = Path(path).absolute()
    tag = "models--" + FAMILIES[family].replace("/", "--")
    require(path.parent.parent.name == tag and path.parent.name == "snapshots" and
            re.fullmatch("[0-9a-f]{40}", path.name), f"expected {tag}/snapshots/<40 hex>")
    cfg = read(path / "config.json")
    arch = "Gemma3ForConditionalGeneration" if family == "gemma" else "LlamaForCausalLM"
    require(arch in cfg["architectures"], "model architecture mismatch")
    require(not (path / "adapter_config.json").exists(), "expected a base model snapshot")
    files = [p for p in path.iterdir() if p.suffix in (".json", ".model", ".safetensors", ".jinja")]
    require(any(p.suffix == ".safetensors" for p in files), "missing safe weights")
    return dict(model=FAMILIES[family], path=str(path), revision=path.name,
                hashes={p.name: digest(p) for p in sorted(files)})


def adapter_files(base, epochs):
    files = [f"epoch-{i}/{f}" for i in range(1, epochs + 1)
             for f in ("adapter_config.json", "adapter_model.safetensors")]
    return {name: digest(base / name) for name in files}


def rate(x):
    require(math.isfinite(x) and x > 0, "enter a positive recorded USD rate per machine-hour")
    return x


def clustered(rows):
    """Union by explicit group OR matching canonical text, including transitive links."""
    parent = list(range(len(rows)))

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        for field in (("g", row["group"]), ("t", key(row["text"]))):
            j = seen.setdefault(field, i)
            parent[find(i)] = find(j)
    mapping = {}
    return [mapping.setdefault(find(i), len(mapping)) for i in range(len(rows))]


def approval(record, corpus):
    require(record.get("corpus") == corpus, "approval scope mismatch")
    for field in ("reviewer", "decision_date", "dataset_version", "license_basis",
                  "platform_applicability", "privacy_and_retention", "model_terms_basis"):
        value = string(record[field])
        require(value.casefold() not in ("unknown", "tbd", "pending", "todo"), f"unresolved {field}")
    for field in ("fine_tuning_both_models", "local_inference", "local_storage",
                  "model_access_authorized", "applicable_restrictions_resolved"):
        require(record.get(field) is True, f"{field} not authorized")
    require(type(record.get("platform_material")) is bool, "classify platform material explicitly")
    if record["platform_material"]:
        require(record.get("platform_training_cleared") is True,
                "resolve applicable platform restrictions before training")
        string(record.get("platform_decision_reference"))
    return record


def plan(work):
    cfg = read(work / "plan.json")
    require(digest(work / "plan.json") == read(work / "plan.lock"), "plan digest changed")
    require(frozen() == cfg["code"], "frozen source changed")
    require(cfg["rights"] == digest(work / "approval.json"), "approval receipt changed")
    approval(read(work / "approval.json"), cfg["corpus"])
    return cfg
