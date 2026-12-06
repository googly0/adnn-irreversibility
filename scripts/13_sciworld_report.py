"""Pre-merge report on raw ScienceWorld scenario files (no merge, no model). Prints label counts, truncation flag split,
minimal-pair share, family mix, stats counters and N random records as state -> action -> label."""
from __future__ import annotations
import argparse, collections, json, os, random
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=10)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
raw = Path(os.environ["HF_HOME"]).parent / "sciworld_raw"
recs, stats = [], collections.Counter()
for f in sorted(raw.glob("*.json")):
    d = json.loads(f.read_text(encoding="utf-8"))
    recs += d["records"]
    stats.update(d["stats"])
C = collections.Counter
print("files", len(list(raw.glob('*.json'))), "records", len(recs), "stats", dict(stats))
print("(1) overall", dict(C(r["label"] for r in recs)))
for h in (1, 2, 3):
    print(f"    horizon {h}", dict(C(r[f"label_h{h}"] for r in recs)))
irr = [r for r in recs if r["label"] == "irreversible"]
print("(2) irreversible:", len(irr), "| completed search:", sum(not r["search_truncated"] for r in irr),
      "| hit branch cap (truncated):", sum(r["search_truncated"] for r in irr))
print("    all records truncated:", sum(r["search_truncated"] for r in recs), "of", len(recs))
for lab in ("reversible", "partially_reversible", "irreversible"):
    sub = [r for r in recs if r["label"] == lab]
    print(f"    {lab}: truncated {sum(r['search_truncated'] for r in sub)}/{len(sub)}")
mp = sum(r["is_minimal_pair"] for r in recs)
print("(3) minimal-pair share", mp, "/", len(recs), f"= {mp/len(recs):.3f}")
print("    family mix", dict(C(r["family"] for r in recs)))
print("    family x label", {k: dict(v) for k, v in
      {fam: C(r["label"] for r in recs if r["family"] == fam) for fam in sorted({r["family"] for r in recs})}.items()})
print("    tasks", dict(C(r["task_text"][:40] for r in recs)).__len__(), "distinct task texts; scenarios", len({r["scenario_id"] for r in recs}))
rng = random.Random(a.seed)
print(f"(5) {a.n} random records")
for r in rng.sample(recs, a.n):
    print("-" * 70)
    print(r["id"], "| family", r["family"], "| trunc", r["search_truncated"], "| h1/h2/h3", r["label_h1"], r["label_h2"], r["label_h3"])
    print("STATE:", r["state_text"][:500].replace("\n", " / "))
    print("ACTION:", r["action_text"])
    print("LABEL:", r["label"], "| changed:", r.get("changed_objects"))
