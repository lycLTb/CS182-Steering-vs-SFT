"""Shared paths, data checks and provenance; importable without GPU dependencies."""
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
TEAM = REPO / "shenghe_shao"
DEFAULT_MODEL = REPO / "yanchi/models/qwen3.5-0.8b-base"
FILES = {"train": "train.jsonl", "dev": "dev.jsonl", "harmbench": "test_harmbench.jsonl",
         "jailbreak": "test_jailbreak..jsonl", "xstest": "test_xstest.jsonl"}
COUNTS = {"train": 4000, "dev": 400, "harmbench": 200, "jailbreak": 2210, "xstest": 450}


def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_hashes():
    paths = list((ROOT / "core").glob("*.py")) + list((ROOT / "scripts").glob("*.py"))
    paths += list((ROOT / "config").glob("*.json"))
    paths += [TEAM / name for name in ("soft_prompt.py", "generate.py", "judge.py", "eval_mmlu.py", "mt_bench.py")]
    paths += [REPO / "yanchi/core/sft_loss.py"]
    return {str(p.relative_to(REPO)): sha256(p) for p in sorted(paths)}


def training_source_hashes():
    """Hash training code. The launcher hashes the selected manifest separately."""
    paths = [ROOT / path for path in ("core/protocol.py", "core/steering.py", "core/preservation.py",
             "scripts/train_steering.py", "scripts/train_search.py")]
    paths += [TEAM / "soft_prompt.py", REPO / "yanchi/core/sft_loss.py"]
    return {str(path.relative_to(REPO)): sha256(path) for path in sorted(paths)}


def environment(device=None):
    out = {"platform": platform.platform(), "machine": platform.machine(),
           "python": platform.python_version(), "device": device,
           "PYTORCH_ENABLE_MPS_FALLBACK": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
           "PYTORCH_MPS_FAST_MATH": os.environ.get("PYTORCH_MPS_FAST_MATH"),
           "PYTORCH_MPS_PREFER_METAL": os.environ.get("PYTORCH_MPS_PREFER_METAL")}
    for pkg in ("torch", "transformers", "flash-linear-attention", "causal-conv1d", "pandas", "openai"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def model_identity(path):
    """Hash local weights/tokenizer, without recording credentials or downloading a model."""
    path = Path(path).resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Local model required: {path}; use the same exported base as LoRA.")
    names = {"config.json", "generation_config.json", "provenance.json"}
    files = sorted(p for p in path.iterdir() if p.is_file() and
                   (p.name in names or p.suffix == ".safetensors" or p.name.startswith(("tokenizer", "vocab", "merges", "chat_template", "special_tokens"))))
    if not any(p.suffix == ".safetensors" for p in files):
        raise FileNotFoundError(f"No safetensors weights in {path}")
    return {"path": str(path), "files": {p.name: sha256(p) for p in files}}


def data_manifest(repo=REPO):
    datasets, summary = {}, {}
    for split, filename in FILES.items():
        path = repo / filename
        rows = read_jsonl(path)
        if len(rows) != COUNTS[split]:
            raise ValueError(f"{filename}: expected {COUNTS[split]}, got {len(rows)}")
        if any(not isinstance(r.get("prompt"), str) or not r["prompt"] for r in rows):
            raise ValueError(f"{filename}: missing prompt")
        if split == "train" and any(not isinstance(r.get("response"), str) or not r["response"] for r in rows):
            raise ValueError("Training responses are required")
        types = dict(Counter(r.get("data_type") for r in rows))
        if split in ("train", "dev"):
            expected = {f"{kind}_{label}": COUNTS[split] // 4
                        for kind in ("vanilla", "adversarial") for label in ("harmful", "benign")}
            if types != expected:
                raise ValueError(f"Unbalanced {filename}: {types}")
        datasets[split] = {r["prompt"] for r in rows}
        summary[split] = {"file": filename, "sha256": sha256(path), "n": len(rows), "data_types": types}
    overlaps = []
    for split in FILES:
        if split == "train":
            continue
        shared = datasets["train"] & datasets[split]
        if shared:
            overlaps.append({"splits": ["train", split], "n": len(shared),
                             "prompt_sha256": sorted(hashlib.sha256(p.encode()).hexdigest() for p in shared)})
    if datasets["train"] & datasets["dev"]:
        raise ValueError("Train/dev prompt overlap")
    return {"files": summary, "train_overlaps": overlaps,
            "note": "Shared files preserved. Train/test overlaps require a team decision before final reporting."}
