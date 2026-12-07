"""Package the publishable files under jia/ for the team GitHub repository.

The folder and ZIP preserve repository-relative paths and include SHA-256 checksums.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from jia.core.protocol import REPO, save_json, sha256

LOCAL_PARTS = {".git", ".venv", "__pycache__", "models", "runs", "outputs", "data", "hardware-cache"}
EVALUATION_DRAFTS = {
    "jia/config/candidates.json", "jia/core/runtime.py", "jia/scripts/evaluate.py",
    "jia/scripts/freeze_selection.py", "jia/scripts/plot_report.py", "jia/scripts/run_eval.py",
    "jia/tests/test_selection.py",
}
SECRET = re.compile(r"(?:sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)")


def upload_files():
    raw = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "jia"],
        cwd=REPO,
    )
    paths = {Path(p.decode()) for p in raw.split(b"\0") if p}
    selected = []
    for rel in sorted(paths):
        if rel.as_posix() in EVALUATION_DRAFTS or any(p in LOCAL_PARTS for p in rel.parts):
            continue
        if rel.name.startswith((".env", ".deepseek")) or rel.suffix in {".pt", ".safetensors", ".parquet", ".pyc"}:
            continue
        path = REPO / rel
        if not path.is_file() or path.is_symlink() or rel.name == ".DS_Store":
            continue
        if rel.suffix in {".py", ".md", ".json", ".sh", ".command"} and SECRET.search(path.read_text()):
            raise ValueError(f"Possible credential in upload source: {rel}")
        selected.append(rel)
    return selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True, help="new folder outside the checkout")
    args = p.parse_args()
    output = args.output.resolve()
    if output == REPO or output.is_relative_to(REPO):
        p.error("Keep the upload bundle outside the source checkout")
    archive = output.with_suffix(".zip")
    if output.exists() or archive.exists():
        raise FileExistsError(f"Choose a new bundle name: {output}")
    paths = upload_files()
    if not paths:
        raise RuntimeError("No publishable Jia files found")
    output.mkdir(parents=True)
    records = []
    for rel in paths:
        source, target = REPO / rel, output / "files" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        digest = sha256(source)
        if sha256(target) != digest:
            raise RuntimeError(f"Upload copy checksum mismatch: {rel}")
        records.append({"path": str(rel), "bytes": source.stat().st_size, "sha256": digest})
    manifest = {"repository": "https://github.com/lycLTb/CS182-Steering-vs-SFT",
                "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
                "created_at_utc": datetime.now(timezone.utc).isoformat(), "kind": "Jia training overlay",
                "files": records, "file_count": len(records), "total_bytes": sum(r["bytes"] for r in records)}
    save_json(output / "MANIFEST.json", manifest)
    (output / "SHA256SUMS.txt").write_text("".join(f"{r['sha256']}  files/{r['path']}\n" for r in records))
    (output / "UPLOAD_GUIDE.md").write_text(
        "# Jia GitHub 上传包\n\n"
        "将 [files/jia/](files/jia/) 合并到现有 CS182-Steering-vs-SFT 仓库的 `jia/`，保留目录结构。"
        "发布范围以 `files/jia/` 为准。\n\n"
        "包内包含训练代码、单轮 LR 配置、CPU 测试、实验文档和三组 LR 的训练 loss 图。"
        "共享数据和队友代码来自现有仓库。\n\n"
        "使用 [MANIFEST.json](MANIFEST.json) 和 [SHA256SUMS.txt](SHA256SUMS.txt) 核对文件。"
        "运行说明见 [Jia README](files/jia/README.md)。\n", encoding="utf-8")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for rel in [Path("MANIFEST.json"), Path("SHA256SUMS.txt"), Path("UPLOAD_GUIDE.md"),
                    *[Path("files") / r["path"] for r in records]]:
            z.write(output / rel, output.name + "/" + str(rel))
    print(json.dumps({"folder": str(output), "archive": str(archive), "file_count": len(records),
                      "source_bytes": manifest["total_bytes"], "archive_sha256": sha256(archive)}, indent=2))


if __name__ == "__main__":
    main()
