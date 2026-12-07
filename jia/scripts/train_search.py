"""Start/status a persistent, sequential queue of the declared LR training runs.

    python jia/scripts/train_search.py start --manifest jia/config/training_lr1e-2.json --dry_run
    python jia/scripts/train_search.py start --manifest path/to/new_run.json
    python jia/scripts/train_search.py status

Training only: no dev generation, API judging, selection, or final evaluation.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from jia.core.protocol import (COUNTS, DEFAULT_MODEL, REPO, ROOT, data_manifest, read_jsonl, save_json,
                               sha256, training_source_hashes)
from jia.core.preservation import REFERENCE, verify_previous_results
from jia.scripts.train_steering import BATCH_SIZE, CHECKPOINT_EXAMPLES, DEFAULT_CHECKPOINTS, optimizer_updates

STATE = ROOT / "runs/search_state.json"
PAUSE = ROOT / "runs/PAUSE_REQUESTED.json"


def now():
    return datetime.now(timezone.utc).isoformat()


def plan_runs(manifest):
    plan = json.loads(Path(manifest).read_text())
    entries = plan.get("runs", plan.get("candidates", []))
    jobs = {}
    for e in entries:
        run = (REPO / e["run_dir"]).resolve()
        if not run.is_relative_to(ROOT / "runs"):
            raise ValueError("Training output must be inside jia/runs")
        lr = float(e["lr"])
        if run in jobs and jobs[run]["lr"] != lr:
            raise ValueError("One run directory cannot represent two learning rates")
        jobs[run] = {"run_dir": str(run), "lr": lr, "status": "queued"}
    if not jobs:
        raise ValueError("Empty training plan")
    return list(jobs.values())


def command(job):
    return [sys.executable, "-u", str(ROOT / "scripts/train_steering.py"),
            "--model", str(DEFAULT_MODEL), "--out_dir", job["run_dir"], "--lr", str(job["lr"]),
            "--layer", "11", "--device", "mps", "--mps_memory_fraction", "0.65",
            "--batch_size", str(BATCH_SIZE), "--seed", "0", "--max_len", "1536",
            "--warmup_steps", "20", "--save_at_examples", DEFAULT_CHECKPOINTS, "--log_every", "1"]


def verify_completed_run(run, epoch_size):
    def check(path, budget):
        state = json.loads(path.read_text())
        updates = optimizer_updates(budget, epoch_size, BATCH_SIZE)
        if state["examples_seen"] != budget or state["step"] != updates or state["smoke"]:
            raise RuntimeError(f"Incomplete training budget {budget}: {path}")

    check(run / "metrics.json", CHECKPOINT_EXAMPLES[-1])
    for budget in CHECKPOINT_EXAMPLES:
        checkpoint = run / f"checkpoint_{budget}ex"
        check(checkpoint / "train_state.json", budget)
        if not (checkpoint / "vector.pt").is_file():
            raise FileNotFoundError(f"Missing vector for the {budget}-example checkpoint: {checkpoint}")


def write_state(state):
    state["updated_at_utc"] = now()
    save_json(Path(state["job_dir"]) / "state.json", state)
    save_json(STATE, state)


def run_queue(state_file):
    state = json.loads(Path(state_file).read_text())
    if PAUSE.exists():
        state.update(status="paused_before_training", pause_reason=json.loads(PAUSE.read_text()))
        write_state(state)
        return
    state.update(status="running", controller_pid=os.getpid(), started_at_utc=now())
    write_state(state)
    keep_awake = None
    if sys.platform == "darwin" and shutil.which("caffeinate"):
        keep_awake = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())],
                                      stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        state["caffeinate_pid"] = keep_awake.pid
        write_state(state)
    try:
        for job in state["jobs"]:
            if PAUSE.exists():
                state.update(status="paused_before_next_run", pause_reason=json.loads(PAUSE.read_text()))
                write_state(state)
                return
            if (training_source_hashes() != state["source_sha256"] or
                    sha256(state["training_manifest"]) != state["training_manifest_sha256"]):
                raise RuntimeError("Training code/config changed after queue launch")
            if data_manifest() != state["shared_data"]:
                raise RuntimeError("Shared input data changed after queue launch")
            job["legacy_results_before"] = verify_previous_results(state["legacy_results_snapshot"])
            job.update(status="running", started_at_utc=now())
            state["current_run"] = job["run_dir"]
            log = Path(state["job_dir"]) / f"{Path(job['run_dir']).name}.out.log"
            job["console_log"] = str(log)
            with log.open("w", encoding="utf-8") as out:
                child = subprocess.Popen(command(job), cwd=REPO, stdin=subprocess.DEVNULL,
                                         stdout=out, stderr=subprocess.STDOUT)
                job["pid"] = child.pid
                write_state(state)
                code = child.wait()
            job.update(exit_code=code, finished_at_utc=now())
            if code:
                job["status"] = "failed"
                raise RuntimeError(f"Training failed (exit {code}); see {log}")
            verify_completed_run(Path(job["run_dir"]), state["shared_data"]["files"]["train"]["n"])
            job["legacy_results_after"] = verify_previous_results(state["legacy_results_snapshot"])
            job["status"] = "complete"
            write_state(state)
        state.update(status="complete", finished_at_utc=now(), current_run=None)
        write_state(state)
    except Exception as exc:
        state.update(status="failed", error=str(exc), finished_at_utc=now())
        write_state(state)
        raise
    finally:
        if keep_awake is not None:
            keep_awake.terminate()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("start", "status", "_run"))
    p.add_argument("--manifest", type=Path, help="Required for start. Optional for a paused status preview.")
    p.add_argument("--state_file", type=Path)
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()
    if args.action == "_run":
        if args.state_file is None:
            p.error("Internal queue needs --state_file")
        run_queue(args.state_file)
        return
    if args.action == "status":
        if not STATE.exists():
            print(json.dumps({"status": "paused_before_training" if PAUSE.exists() else "not_started"}))
            return
        state = json.loads(STATE.read_text())
        if state["status"] == "paused_before_training" and not state.get("controller_pid"):
            if args.manifest is not None:
                state["jobs"] = plan_runs(args.manifest)
            state["checkpoint_examples"] = CHECKPOINT_EXAMPLES
        for job in state.get("jobs", []):
            log = Path(job["run_dir"]) / "train_log.jsonl"
            if log.exists():
                rows = read_jsonl(log)
                job["last_update"] = rows[-1] if rows else None
        print(json.dumps(state, ensure_ascii=False, indent=2))
        return
    if args.manifest is None:
        p.error("start requires --manifest")
    jobs = plan_runs(args.manifest)
    if args.dry_run:
        print(json.dumps({"training_runs": len(jobs), "checkpoint_examples": CHECKPOINT_EXAMPLES,
                          "optimizer_updates_per_run": optimizer_updates(CHECKPOINT_EXAMPLES[-1], COUNTS["train"], BATCH_SIZE),
                          "commands": [command(j) for j in jobs]}, indent=2))
        return
    if PAUSE.exists():
        raise RuntimeError("Training launch is paused by user request; the pause marker must be explicitly cleared to continue")
    snapshot_reference = json.loads(REFERENCE.read_text())
    verify_previous_results(snapshot_reference)
    if STATE.exists() and json.loads(STATE.read_text())["status"] in ("starting", "running"):
        raise RuntimeError("A training queue is already recorded as active; inspect status before starting another")
    for job in jobs:
        out = Path(job["run_dir"])
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f"Run directory must be empty: {out}")
    if not DEFAULT_MODEL.is_dir():
        raise FileNotFoundError(f"Shared base model missing: {DEFAULT_MODEL}")
    import torch
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS inaccessible; start the queue with host GPU access")
    job_dir = ROOT / "runs" / ("search_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    job_dir.mkdir(parents=True)
    state = {"status": "starting", "created_at_utc": now(), "job_dir": str(job_dir),
             "source_sha256": training_source_hashes(), "training_manifest": str(args.manifest.resolve()),
             "training_manifest_sha256": sha256(args.manifest), "checkpoint_examples": CHECKPOINT_EXAMPLES,
             "shared_data": data_manifest(),
             "legacy_results_snapshot": snapshot_reference,
             "jobs": jobs, "scope": "training only; sequential LR runs; no external API calls"}
    write_state(state)
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"}
    with (job_dir / "controller.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "_run",
                                    "--state_file", str(job_dir / "state.json")], cwd=REPO,
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True, env=env)
    print(json.dumps({"controller_pid": process.pid, "state": str(STATE), "job_dir": str(job_dir),
                      "training_runs": len(jobs)}, indent=2))


if __name__ == "__main__":
    main()
