"""One private single-GPU task. Invoked by paired.py after validating the run."""
import math
import os
import platform
import random
import sys
import time
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import (encode, require, adapter_files, known_job, load_rows, digest, read,
                  parse, snapshot, store, plan)


def hardware(torch, cfg):
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "expose exactly one GPU via CUDA_VISIBLE_DEVICES")
    require(torch.cuda.is_bf16_supported(), "BF16-capable GPU required")
    gpu = torch.cuda.get_device_properties(0)
    packages = ["torch", "numpy", "transformers", "tokenizers", "safetensors", "peft", "accelerate"]
    if cfg["mode"] == "nf4":
        packages.append("bitsandbytes")
    return dict(gpu=gpu.name, total_bytes=gpu.total_memory,
                compute_capability=list(torch.cuda.get_device_capability(0)),
                cuda=torch.version.cuda, python=platform.python_version(),
                platform=platform.platform(), versions={p: version(p) for p in packages})


class Meter:
    """CUDA synchronization brackets elapsed seconds. Values include a resident model."""
    def __init__(self, torch, hourly):
        self.cuda = torch.cuda
        self.hourly = hourly
        self.records = []

    def start(self):
        self.cuda.synchronize()
        self.cuda.reset_peak_memory_stats()
        self.t = time.perf_counter()

    def stop(self, stage, **fields):
        self.cuda.synchronize()
        sec = time.perf_counter() - self.t
        self.records.append(dict(stage=stage, seconds=sec, estimated_usd=sec * self.hourly / 3600,
                                 allocated_peak_bytes=self.cuda.max_memory_allocated(),
                                 reserved_peak_bytes=self.cuda.max_memory_reserved(), **fields))


def make_model(torch, cfg, family, adapter=None):
    import peft
    import transformers as hf
    path = cfg["models"][family]["path"]
    common = dict(trust_remote_code=False, local_files_only=True)
    tok = hf.AutoTokenizer.from_pretrained(path, **common)
    require(tok.bos_token_id is not None and tok.eos_token_id is not None, "missing BOS/EOS")
    model_cls = hf.Gemma3ForConditionalGeneration if family == "gemma" else hf.LlamaForCausalLM
    if cfg["mode"] == "nf4":
        common["quantization_config"] = hf.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["lm_head", "vision_tower", "multi_modal_projector"])
    base = model_cls.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0},
                                     use_safetensors=True, attn_implementation="sdpa", **common)
    if adapter is None:
        if cfg["mode"] == "nf4":
            base = peft.prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        targets = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
        include = [n for n, _ in base.named_modules() if n.rsplit(".", 1)[-1] in targets and
                   ".layers." in n and (family != "gemma" or "language_model" in n)]
        layers = (base.config.text_config if family == "gemma" else base.config).num_hidden_layers
        require(len(include) == len(targets) * layers, "language projection inventory mismatch")
        spec = peft.LoraConfig(r=cfg["rank"], lora_alpha=cfg["alpha"], target_modules=include,
                               lora_dropout=cfg["dropout"], bias="none", task_type="CAUSAL_LM")
        model = peft.get_peft_model(base, spec)
        require(all("lora_" in n for n, p in model.named_parameters() if p.requires_grad),
                "unexpected trainable base parameter")
    else:
        model = peft.PeftModel.from_pretrained(base, str(adapter), is_trainable=False,
                                               local_files_only=True)
        model.eval()
    return tok, model


def windowed(order, accumulation):
    for i in range(0, len(order), accumulation):
        yield order[i:i + accumulation]


def train_epochs(torch, model, train, dev, cfg, out, seed, meter):
    params = [p for p in model.parameters() if p.requires_grad]
    require(len(params), "missing adapter parameters")
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.)
    rng = random.Random(seed)

    def loss(example):
        ids, y = example
        x = torch.tensor([ids], device="cuda", dtype=torch.long)
        labels = torch.tensor([y], device="cuda", dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(input_ids=x, attention_mask=torch.ones_like(x),
                         labels=labels, use_cache=False).loss

    for ep in range(1, cfg["epochs"] + 1):
        for phase, samples in [("train", train), ("dev", dev)]:
            meter.start()
            training = phase == "train"
            model.train(training)
            order = list(range(len(samples)))
            if training:
                rng.shuffle(order)
            sizes = [len(y) - y.count(-100) for _, y in samples]
            nll = torch.zeros((), device="cuda", dtype=torch.float64)
            steps = 0
            for batch in windowed(order, cfg["accumulation"]):
                total = sum(sizes[i] for i in batch)
                if training:
                    opt.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(training):
                    for i in batch:
                        value = loss(samples[i])
                        nll += value.detach().to(torch.float64) * sizes[i]
                        if training:
                            (value * (sizes[i] / total)).backward()
                if training:
                    torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"], error_if_nonfinite=True)
                    opt.step()
                    steps += 1
            avg = nll.item() / sum(sizes)
            require(math.isfinite(avg), "nonfinite mean loss")
            meter.stop(phase, epoch=ep, samples=len(samples), optimizer_steps=steps,
                       prompt_tokens=sum(len(x) for x, _ in samples) - sum(sizes),
                       target_tokens=sum(sizes), response_loss_per_token=avg)
            print(f"{phase} epoch {ep} mean completion loss {avg:.6f}", flush=True)
        meter.start()
        model.save_pretrained(str(out / f"epoch-{ep}"), safe_serialization=True,
                              save_embedding_layers=False)
        meter.stop("checkpoint", epoch=ep)


def generate(torch, tok, model, rows, cfg, task, meter, out):
    from transformers import GenerationConfig
    gen = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=cfg["max_new"],
                           bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
                           pad_token_id=tok.eos_token_id, use_cache=True)
    predictions = []
    meter.start()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for row in rows:
            torch.cuda.synchronize()
            t = time.perf_counter()
            ids = encode(tok, row, task, cfg["vocab"], cfg, False)
            x = torch.tensor([ids], device="cuda", dtype=torch.long)
            output = model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                                    generation_config=gen)
            answer_ids = output[0, len(ids):].tolist()
            eos = bool(answer_ids and answer_ids[-1] == tok.eos_token_id)
            raw = tok.decode(answer_ids[:-1] if eos else answer_ids, skip_special_tokens=False,
                             clean_up_tokenization_spaces=False)
            _, valid = parse(raw, task)
            torch.cuda.synchronize()
            predictions.append(dict(id=row["id"], response=raw, valid=valid, eos=eos,
                                    prompt_tokens=len(ids), generated_tokens=len(answer_ids),
                                    seconds=time.perf_counter()-t))
    meter.stop("generate", samples=len(rows),
               prompt_tokens=sum(x["prompt_tokens"] for x in predictions),
               generated_tokens=sum(x["generated_tokens"] for x in predictions),
               invalid=sum(not x["valid"] for x in predictions),
               missing_eos=sum(not x["eos"] for x in predictions))
    store(out / "predictions.jsonl", predictions, lines=True)


def main(phase, work, job, data=None):
    t0 = time.perf_counter()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    m, seed, task = known_job(job)
    work = Path(work)
    cfg = plan(work)
    require(phase in ("fit", "predict"), "invalid stage")
    require(snapshot(cfg["models"][m]["path"], m) == cfg["models"][m], "snapshot changed")
    fit = work / "fit" / job
    out = work / phase / job
    out.mkdir(parents=True, exist_ok=False)
    if phase == "fit":
        require(data is not None and not (work / "fit.lock").exists(), "fit stage closed")
        files = [Path(data) / (k + ".jsonl") for k in ("train", "dev")]
        require([digest(f) for f in files] == cfg["splits"], "training input drift")
        train, dev = [load_rows(p) for p in files]
        adapter = None
    else:
        require(data is None, "test worker only reads blinded input")
        lock = read(work / "fit.lock")
        require(digest(fit / "receipt.json") == lock["jobs"][job], "fit receipt drift")
        fitted = read(fit / "receipt.json")
        require(fitted["files"] == adapter_files(fit, cfg["epochs"]), "adapter drift")
        require(digest(work / "blind.jsonl") == lock["blind"], "blind file changed")
        rows = load_rows(work / "blind.jsonl", False)
        adapter = fit / f"epoch-{cfg['epochs']}"
    preflight = time.perf_counter() - t0
    import torch
    import transformers
    hw = hardware(torch, cfg)
    if phase == "predict":
        require(hw == fitted["platform"], "changed serving hardware or software")
    transformers.set_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    meter = Meter(torch, cfg["usd_hour"])
    meter.start()
    tok, model = make_model(torch, cfg, m, adapter)
    meter.stop("load", trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    if phase == "fit":
        meter.start()
        train, dev = [[encode(tok, r, task, cfg["vocab"], cfg, True) for r in split]
                      for split in (train, dev)]
        meter.stop("preprocess")
        train_epochs(torch, model, train, dev, cfg, out, seed, meter)
        outputs = adapter_files(out, cfg["epochs"])
    else:
        generate(torch, tok, model, rows, cfg, task, meter, out)
        outputs = {"predictions.jsonl": digest(out / "predictions.jsonl")}
    elapsed = time.perf_counter() - t0
    store(out / "receipt.json", dict(job=job, plan=digest(work / "plan.json"),
          phase=phase, platform=hw, files=outputs, seconds=elapsed,
          estimated_usd=cfg["usd_hour"] * elapsed / 3600, preflight_seconds=preflight,
          stages=meter.records))


if __name__ == "__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
