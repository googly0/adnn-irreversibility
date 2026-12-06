"""Re-search truncated PARTIALLY_REVERSIBLE ScienceWorld records with a larger undo-candidate cap (DEVIATIONS D8).
Reversible labels are never re-searched (an undo was found). Truncated irreversible records are not re-searched
(a 12-candidate search takes 100-1500+ s each and mostly stays truncated); they are flagged unverified at merge.
Resumable (one result file per record), time-boxed (--deadline-hours), stops cleanly at the deadline.
    python scripts/15_rerun_truncated.py --cap 12 --workers 6 --deadline-hours 10
    python scripts/15_rerun_truncated.py --cap 12 --limit 12 --out-dir <dir>      # timing estimate on a sample
"""
from __future__ import annotations

import argparse, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CACHE = Path(os.environ.get("HF_HOME", "")).parent
RAW = CACHE / "sciworld_raw"
_ENV = None


def pending_records() -> list[dict]:
    out = []
    for f in sorted(RAW.glob("*.json")):
        out += [r for r in json.loads(f.read_text(encoding="utf-8"))["records"]
                if r["label"] == "partially_reversible" and r["search_truncated"]]
    return out


def work(args: tuple) -> str:
    global _ENV
    rec, cap, out_dir, deadline = args
    out = Path(out_dir) / f'{rec["id"]}.json'
    if out.exists() or time.time() > deadline:
        return "skip"
    from sciworld.core import new_env
    from sciworld.labeler import analyse
    _ENV = _ENV or new_env()
    rp, t0 = rec["replay"], time.time()
    o = analyse(_ENV, rp["task"], rp["variation"], rp["prefix"], rec["action_text"], max_branch=cap, prefer_inverse=True)
    res = {"id": rec["id"], "cap": cap, "seconds": round(time.time() - t0, 1), "old_label": rec["label"]}
    if o is None:
        res["outcome"] = None
    else:
        res.update(outcome=True, label=o.label(3), label_h1=o.label(1), label_h2=o.label(2), label_h3=o.label(3),
                   restore_depth_exact=o.exact_depth, restore_depth_approx=o.approx_depth, search_nodes=o.nodes,
                   search_truncated=o.truncated, outside_changed=o.outside_changed, changed_objects=list(o.changed))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res), encoding="utf-8")
    return "done"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=12)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="only the first N pending records (timing sample)")
    ap.add_argument("--deadline-hours", type=float, default=10.0)
    ap.add_argument("--out-dir", default=str(CACHE / "sciworld_rerun"))
    a = ap.parse_args()
    recs = pending_records()
    recs = recs[:: max(1, len(recs) // a.limit)][: a.limit] if a.limit else recs
    deadline = time.time() + a.deadline_hours * 3600
    print(f"{len(recs)} records, cap {a.cap}, deadline in {a.deadline_hours} h", flush=True)
    done = 0
    with Pool(a.workers) as p:
        for status in p.imap_unordered(work, [(r, a.cap, a.out_dir, deadline) for r in recs]):
            done += status == "done"
            print(status, done, flush=True)
