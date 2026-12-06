"""Audit of kept ScienceWorld records: what did the game answer to each candidate action, and does the in-room
signature drift on its own (idle wait1) in that state?  Writes <cache>/sciworld_audit.json.  Resumable per file."""
from __future__ import annotations

import argparse, json, os, re, sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CACHE = Path(os.environ.get("HF_HOME", "")).parent
RAW, OUT = CACHE / "sciworld_raw", CACHE / "sciworld_audit"


def audit_file(path: Path) -> str:
    from sciworld.core import exact_state, new_env, restore
    out = OUT / path.name
    if out.exists():
        return path.name
    env, rows, idle_cache = new_env(), [], {}
    for r in json.loads(path.read_text(encoding="utf-8"))["records"]:
        rp = r["replay"]
        key = (rp["task"], rp["variation"], tuple(rp["prefix"]))
        if key not in idle_cache:
            restore(env, rp["task"], rp["variation"], rp["prefix"])
            s0 = exact_state(env)
            env.step("wait1")
            idle_cache[key] = exact_state(env) != s0
        restore(env, rp["task"], rp["variation"], rp["prefix"])
        obs, reward, done, info = env.step(r["action_text"])
        rows.append({"id": r["id"], "action": r["action_text"], "label": r["label"], "obs": obs,
                     "idle_drift_in_room": idle_cache[key]})
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows), encoding="utf-8")
    return path.name


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    files = sorted(RAW.glob("*.json"))
    with Pool(a.workers) as p:
        for n in p.imap_unordered(audit_file, files):
            print("done", n, flush=True)
