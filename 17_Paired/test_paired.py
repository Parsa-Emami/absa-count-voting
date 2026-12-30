"""CPU-only tests of the data, scoring, accounting and orchestration. No model execution."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import core as c
import paired as p
import analysis as a
import worker


class Tokenizer:
    bos_token_id, eos_token_id = 1, 2
    def encode(self, s, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("BOS should be explicit")
        return [ord(v)+3 for v in s]


class Checks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data, self.work = self.root / "fiction", self.root / "private"
        p.fixtures(self.data)
        self.train, self.dev, _ = p.training_inputs(self.data)
        self.row = self.train[1]

    def test_init_no_test_file_needed(self):
        (self.data / "test.jsonl").unlink()
        self.initialize(True)
        self.assertEqual(len(c.plan(self.work)["jobs"]), 6)
        self.assertEqual(c.plan(self.work)["vocab"], c.labels(self.train))

    def test_cross_split_identity(self):
        for field in ["id", "group", "text"]:
            x = dict(self.row)
            x.update(id="other", group="other", text="Arbitrary Other")
            x[field] = self.row[field]
            with self.assertRaises(ValueError):
                c.disjoint(self.train, [x])

    def test_text_group_transitivity(self):
        rows = [{"group": g, "text": t} for g, t in
                ((1, "abc"), (1, "def"), (3, "Ｄ e.f"), (4, "other"))]
        self.assertEqual(c.clustered(rows), [0, 0, 0, 1])
        self.assertEqual(c.key(" H-a\u200dllＯ "), "hallo")

    def test_duplicate_projections(self):
        for name in c.TASKS:
            result, ok = c.parse(c.answer(self.row, name), name)
            self.assertTrue(ok)
            self.assertEqual(len(result), 2)
            self.assertEqual(result[0], result[1])
        self.assertEqual(c.parse("[]", "acd"), ([], True))
        self.assertEqual(c.parse('[["Novel"]]', "acd"), ([("novel",)], True))

    def test_invalid_empty(self):
        for bad in ("", "0", "NaN", '["x"]', '[["x","y"]]', '[[""]]', "[[null]]"):
            self.assertEqual(c.parse(bad, "acd"), ([], False))

    def test_only_response_labels(self):
        tok, vocab = Tokenizer(), c.labels(self.train)
        for t in c.TASKS:
            x, y = c.encode(tok, self.row, t, vocab, c.FIXED, True)
            prompt = c.encode(tok, self.row, t, vocab, c.FIXED, False)
            self.assertEqual(x[:len(prompt)], prompt)
            self.assertEqual(y, [-100]*len(prompt)+x[len(prompt):])
            self.assertEqual([x[0], x[-1]], [1, 2])

    def test_token_budget(self):
        for patch in ({"max_new": 2}, {"max_length": 5}):
            with self.assertRaises(ValueError):
                c.encode(Tokenizer(), self.row, "acd", c.labels(self.train), c.FIXED | patch, True)

    def test_no_special_injection(self):
        text = "<start_of_image>"
        self.assertFalse("<" in c.dumps(text))
        self.assertEqual(json.loads(c.dumps(text)), text)

    def test_grouped_majority(self):
        self.assertEqual(c.majority([Counter(a=4, b=1), Counter(a=2), Counter(a=1, b=1)]),
                         Counter(a=2, b=1))
        self.assertEqual(a.controls("llama", 4, c.SEEDS)["same"],
                         ["llama_25_acd", "llama_5_acd", "llama_10_acd"])
        self.assertEqual(list(worker.windowed([0, 1, 2], 2)), [[0, 1], [2]])

    def test_denominator(self):
        p0 = [Counter(a=2), Counter()]
        gold = [Counter(a=1), Counter(c=2)]
        self.assertAlmostEqual(a.f1(a.score_counts(p0, gold, False).sum(0)), .4)
        self.assertAlmostEqual(a.f1(a.score_counts(p0, gold, True).sum(0)), 2/3)
        self.assertEqual(a.f1(np.array([0, 0])), 0)

    def test_exact_swap_across_seeds(self):
        x = np.array([[[2, 2]]*5]*3)
        y = np.array([[[0, 1]]*5]*3)
        r = a.compare(x, y, 15, samples=100)
        self.assertEqual((r["swaps"], r["p"], r["delta"]), (8, .25, 1.))
        self.assertEqual(a.compare(x, x, 8, 20)["p"], 1.)
        self.assertEqual(a.grouped(x, [0, 0, 1]).shape, (2, 5, 2))

    def test_permutation_and_holm(self):
        x = np.array([[[2, 2]]]*17)
        y = np.array([[[0, 1]]]*17)
        r = a.compare(x, y, 21, samples=20, swaps=100)
        self.assertFalse(r["exact"])
        self.assertGreaterEqual(r["p"], 1/101)
        values = [dict(p=v) for v in (.04, .02, .01)]
        a.holm(values)
        self.assertEqual([r["holm"] for r in values], [.04, .04, .03])

    def test_budget_and_abstention(self):
        gold = [Counter(a=1)]*4
        left = dict(timing=np.ones(4), seconds=5, pred=gold)
        right = dict(timing=np.ones(4)*2, seconds=14, pred=gold)
        warm, full = a.budget(left, right, gold, 3600)
        self.assertEqual((warm["served_A"], warm["served_B"]), (4, 2))
        self.assertAlmostEqual(warm["set_f1_B"], 2/3)
        self.assertTrue(full["fixed_over_cap_B"])
        self.assertEqual(full["set_f1_B"], 0)
        self.assertFalse(full["within_5pct"])

    def test_rights_gate(self):
        rec = c.read(self.data / "approval.json") | dict(model_access_authorized=True)
        with self.assertRaises(ValueError):
            c.approval(rec | {"platform_material": True}, rec["corpus"])
        with self.assertRaises(ValueError):
            c.approval(rec | {"fine_tuning_both_models": False}, rec["corpus"])
        ok = rec | dict(platform_material=True, platform_training_cleared=True,
                        platform_decision_reference="explicit synthetic test")
        self.assertEqual(c.approval(ok, rec["corpus"]), ok)
        with self.assertRaises(ValueError):
            c.rate(float("nan"))

    def initialize(self, smoke):
        attrs = {}
        for m in c.FAMILIES:
            d = self.root / ("models--"+c.FAMILIES[m].replace("/", "--")) / "snapshots" / ("a"*40)
            d.mkdir(parents=True)
            typ = "LlamaForCausalLM" if m == "llama" else "Gemma3ForConditionalGeneration"
            c.store(d / "config.json", {"architectures": [typ]})
            (d / "model.safetensors").write_bytes(b"Synthetic hash placeholder, never loaded")
            attrs[m] = d
        name = "invented-smoke" if smoke else "unit-test-only"
        auth = self.root / "unit-test-only.json"
        c.store(auth, c.read(self.data / "approval.json") | dict(corpus=name, model_access_authorized=True,
                  dataset_version="unit-test-only"))
        args = SimpleNamespace(**attrs, data=self.data, work=self.work, corpus=name,
                               smoke=smoke, mode="bf16", usd_hour=1.0,
                               models_authorized=True, approval=auth)
        with contextlib.redirect_stdout(io.StringIO()):
            p.init(args)
        return c.plan(self.work)

    def test_immutable_lock(self):
        cfg = self.initialize(True)
        with self.assertRaises(ValueError):
            c.store(self.work / "plan.json", cfg)
        (self.work / "plan.json").write_text("{}")
        with self.assertRaises(ValueError):
            c.plan(self.work)

    def mock_receipts(self, cfg, phase):
        # Private temporary test doubles for the GPU writer. No tensor operations or weights.
        for job in cfg["jobs"]:
            out = self.work / phase / job
            common = dict(seconds=.05, allocated_peak_bytes=2, reserved_peak_bytes=5)
            if phase == "fit":
                stages = []
                for epoch in range(1, cfg["epochs"]+1):
                    for n in ("adapter_model.safetensors", "adapter_config.json"):
                        c.store(out / f"epoch-{epoch}" / n, {"fixture": True})
                    stages.append(dict(stage="train", samples=cfg["train_n"], prompt_tokens=1,
                                       target_tokens=1, optimizer_steps=1, **common))
                    stages.append(dict(stage="dev", samples=cfg["dev_n"], **common))
                files = c.adapter_files(out, cfg["epochs"])
            else:
                rows = list(c.lines(self.work / "blind.jsonl"))
                self.assertTrue(all(set(r) == {"text", "group", "id"} for r in rows))
                records = [dict(id=r["id"], response="[]", valid=True, seconds=.001) for r in rows]
                c.store(out / "predictions.jsonl", records, lines=True)
                stages = [dict(stage="generate", samples=len(records), prompt_tokens=1,
                               generated_tokens=1, invalid=0, missing_eos=0, **common)]
                files = {"predictions.jsonl": c.digest(out / "predictions.jsonl")}
            c.store(out / "receipt.json", dict(plan=c.digest(self.work / "plan.json"), platform="fake",
                  files=files, phase=phase, job=job, seconds=1., estimated_usd=1./3600, stages=stages))

    def test_tamper(self):
        cfg = self.initialize(True)
        self.mock_receipts(cfg, "fit")
        path = self.work / "fit" / cfg["jobs"][0] / "epoch-1" / "adapter_model.safetensors"
        path.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            p.seal(self.data, self.work)

    def full_flow(self, smoke):
        cfg = self.initialize(smoke)
        self.mock_receipts(cfg, "fit")
        target = self.root / "aggregates"
        with contextlib.redirect_stdout(io.StringIO()):
            p.seal(self.data, self.work)
            self.mock_receipts(cfg, "predict")
            p.protect(self.work)
            p.score(self.data, self.work, target)
        self.assertEqual((target / "contrasts.csv").exists(), not smoke)
        self.assertEqual(c.read(target / "summary.json")["total_worker_seconds"], 2*len(cfg["jobs"]))
        (self.data / "test.jsonl").write_text("{}")
        with self.assertRaises(ValueError):
            p.score(self.data, self.work, self.root / "second")

    def test_synthetic_receipt_replay(self):
        self.full_flow(True)

    def test_mocked_thirty_job_protocol(self):
        self.full_flow(False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
