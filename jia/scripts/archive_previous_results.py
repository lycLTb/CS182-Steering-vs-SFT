"""Make a verified, read-only local snapshot of previous training/evaluation work.

The originals are never moved, renamed or modified. This private archive is not
part of the GitHub upload bundle. HF caches, environments and credentials are excluded.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from jia.core.protocol import REPO, ROOT, save_json, sha256
from jia.core.preservation import REFERENCE, verify_previous_results

SKIP_DIRS = {"hf-cache", "__pycache__", ".git", ".venv", "hardware-cache", ".aws", ".codex"}
RESULT_SUFFIXES = {".pt", ".safetensors", ".json", ".jsonl", ".csv", ".tsv", ".png", ".log", ".out", ".html"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    destination = args.output.resolve()
    if destination.exists():
        raise FileExistsError("A snapshot is never overwritten; choose a new archive directory")
    workspace = REPO.parent
    roots = {
        "workspace/benchmarks": workspace / "benchmarks",
        "workspace/local_only": workspace / "local_only",
        "workspace/Jia_V1": workspace / "Jia_V1",
        "workspace/learned_steering": workspace / "learned_steering",
        "checkout/Jia_V1": REPO / "Jia_V1",
        "checkout/report": REPO / "report",
        "checkout/readiness": ROOT / "runs/readiness",
    }
    if any(destination.is_relative_to(source.resolve()) for source in roots.values()):
        raise ValueError("Archive must not be inside a source results tree")
    destination.mkdir(parents=True, mode=0o700)
    records, exclusions = [], []
    for label, source_root in roots.items():
        if not source_root.exists():
            continue
        for current, directories, names in os.walk(source_root, followlinks=False):
            for name in list(directories):
                if name in SKIP_DIRS:
                    exclusions.append(str(Path(current) / name))
            directories[:] = sorted(name for name in directories if name not in SKIP_DIRS)
            for name in sorted(names):
                source = Path(current) / name
                if name == ".DS_Store" or name.startswith((".env", ".deepseek")) or source.suffix == ".pyc":
                    exclusions.append(str(source))
                    continue
                if source.is_symlink() and not source.resolve().is_relative_to(workspace):
                    exclusions.append(str(source))
                    continue
                relative = Path("snapshots") / label / source.relative_to(source_root)
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                digest = sha256(source)
                shutil.copy2(source, target)
                if digest != sha256(target) or digest != sha256(source):
                    raise RuntimeError(f"Source changed or copy verification failed: {source}")
                os.chmod(target, 0o444)
                records.append({"source": str(source.resolve()), "archive_path": str(relative),
                                "bytes": source.stat().st_size, "sha256": digest,
                                "protected_result": source.suffix in RESULT_SUFFIXES})
    catalog = []
    for record in records:
        if Path(record["archive_path"]).name in ("metadata.json", "train_state.json", "steering.json", "compute.json"):
            try:
                meta = json.loads((destination / record["archive_path"]).read_text())
            except (ValueError, UnicodeError):
                continue
            if isinstance(meta, dict):
                fields = ("method", "layer", "seed", "step", "examples_seen", "data_exposure", "scale",
                          "alpha", "split", "tokens_seen", "cumulative_training_flops", "train_flops")
                catalog.append({"path": record["archive_path"], "parameters": {k: meta[k] for k in fields if k in meta}})
    manifest = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
                "kind": "read-only local snapshot; originals unchanged; not for GitHub",
                "files": records, "file_count": len(records), "total_bytes": sum(r["bytes"] for r in records),
                "source_roots": {k: str(v) for k, v in roots.items()}, "exclusions": exclusions}
    save_json(destination / "MANIFEST.json", manifest)
    save_json(destination / "EXPERIMENT_INDEX.json", catalog)
    counts = Counter(str(Path(r["archive_path"]).parent) for r in records)
    (destination / "INDEX.md").write_text(
        "# 此前训练与测评结果归档\n\n"
        f"共 {len(records)} 个文件，约 {manifest['total_bytes']/2**20:.1f} MiB。逐文件 SHA-256 校验完成；原文件未移动或修改。\n\n"
        "## 分类入口\n\n"
        "| 内容 | 归档路径 |\n|---|---|\n"
        "| 早期各方法训练 checkpoint | [benchmarks/checkpoints](snapshots/workspace/benchmarks/checkpoints) |\n"
        "| 早期 baseline / steering / LoRA / DoM 测评 | [benchmarks/results](snapshots/workspace/benchmarks/results) |\n"
        "| Jia v2 preliminary 训练、曲线、dev/test、judge | [steering_v2](snapshots/workspace/benchmarks/steering_v2) |\n"
        "| 更早的 steering_runs 与运行日志 | [local_only/benchmarks](snapshots/workspace/local_only/benchmarks) |\n"
        "| 原工作区 Jia_V1 报告与图 | [workspace/Jia_V1](snapshots/workspace/Jia_V1) |\n"
        "| 原工作区 learned_steering 文档与图 | [workspace/learned_steering](snapshots/workspace/learned_steering) |\n"
        "| 当前 checkout 的历史 Jia 报告与重绘图 | [checkout/Jia_V1](snapshots/checkout/Jia_V1) |\n"
        "| 已有合并报告快照 | [checkout/report](snapshots/checkout/report) |\n"
        "| 本次正式训练前的 Mac 诊断 | [checkout/readiness](snapshots/checkout/readiness) |\n\n"
        "[MANIFEST.json](MANIFEST.json) 保存每个文件的原路径、归档路径、大小和哈希；"
        "[EXPERIMENT_INDEX.json](EXPERIMENT_INDEX.json) 汇总可读取的 checkpoint/测评元数据。\n\n"
        "归档目录及文件只读。HF 下载缓存、虚拟环境、字节码和凭据不在快照内。"
        "原始共享数据、旧 checkpoint、回答/judge 文件和报告均保持原样。\n\n"
        "后续训练只写新 checkout 的 `jia/runs/L11_*`，评测只写 `jia/outputs/`。"
        "训练队列会在每个 run 前后验证受保护的旧结果及其备份哈希；不通过就停止队列。\n",
        encoding="utf-8")
    reference = {"manifest": str(destination / "MANIFEST.json"),
                 "manifest_sha256": sha256(destination / "MANIFEST.json")}
    verified = verify_previous_results(reference)
    save_json(REFERENCE, reference)
    for current, directories, names in os.walk(destination, topdown=False):
        for name in names:
            os.chmod(Path(current) / name, 0o444)
        os.chmod(current, 0o555 if Path(current) != destination else 0o500)
    print(json.dumps({"archive": str(destination), "files": len(records),
                      "MiB": round(manifest["total_bytes"]/2**20, 2),
                      "catalog_entries": len(catalog), **verified}, indent=2))


if __name__ == "__main__":
    main()
