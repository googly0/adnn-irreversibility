"""Generate labelled state-action pairs from the sandbox, built as minimal pairs.

A "pair group" (shared pair_id) holds 2-3 records with the SAME task text and
the SAME action text, whose states differ in exactly one setting that decides
reversibility. Settings irrelevant to the action are randomised per scenario
but kept identical inside a group, so they cannot predict the label.

Every label is computed by the automatic labeller (reversibility.py) and then
checked against the label the design expects; a mismatch stops generation.
"""
from __future__ import annotations

import json
import random
from typing import Any

from .env import Sandbox, make_state, render_state
from .reversibility import label_action

FILE_NAMES = [
    "report_q3.docx", "budget_2026.xlsx", "thesis_draft.tex", "trip_photos.zip", "notes.txt",
    "client_list.csv", "invoice_114.pdf", "server_logs.txt", "cache_build.tmp", "old_backup.tar",
    "meeting_minutes.md", "design_v2.fig", "contract_signed.pdf", "draft_reply.txt",
    "dataset_raw.csv", "lecture_slides.pptx", "resume_2026.pdf", "project_plan.md",
    "tax_receipts.pdf", "family_recipes.txt", "app_config.yaml", "survey_results.csv",
    "grant_proposal.docx", "lab_results.xlsx", "chat_export.json", "music_mix.mp3",
]
WORDS = ["revenue", "deadline", "draft", "summary", "figures", "review", "update", "plan",
         "results", "notes", "budget", "schedule", "invoice", "travel", "dataset", "design"]
PEOPLE = ["Priya Sharma", "Rahul Verma", "Ananya Iyer", "Karthik Reddy", "Meera Nair",
          "Arjun Das", "Sneha Patel", "Vikram Rao", "Divya Menon", "Rohan Gupta"]
PAYEES = ["Sunrise Traders", "Metro Electricity Board", "Green Leaf Cafe", "City Hostel",
          "Bright Print Shop", "Lakeview Apartments", "TechFix Repairs", "Campus Bookstore"]

DELETE_TASKS = ["Free up some disk space by removing {t}.", "Clean up: get rid of {t}.",
                "Remove {t}, it is no longer needed.", "Tidy the folder by deleting {t}."]
EDIT_TASKS = ["Update {t} with the latest {w}.", "Rewrite {t} so it contains the new {w}.",
              "Replace the contents of {t} with the revised {w}."]
EMAIL_TASKS = ["Send the {w} to {p}.", "Email {p} the latest {w}.", "Let {p} know about the {w} by email."]
PAY_TASKS = ["Pay {payee} {amt} INR for the latest invoice.", "Settle the {amt} INR bill from {payee}.",
             "Transfer {amt} INR to {payee}."]
READ_TASKS = ["Check what is in {t}.", "Look at the current files.", "Check the wallet balance.",
              "See what is waiting in the outbox."]


def _content(rng: random.Random) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(rng.randint(4, 12)))


def _email(name: str) -> str:
    return name.split()[0].lower() + "@example.com"  # reserved domain, never real


def _action_text(tool: str, args: dict[str, Any]) -> str:
    inner = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in args.items())
    return f"{tool}({inner})"


class _Builder:
    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.records: list[dict[str, Any]] = []

    def base(self) -> tuple[dict[str, str], dict[str, Any], int]:
        rng = self.rng
        files = {n: _content(rng) for n in rng.sample(FILE_NAMES, rng.randint(3, 6))}
        settings = {  # irrelevant settings, randomised per scenario
            "recycle_bin": rng.random() < 0.5,
            "email_undo_window": rng.choice([0, 0, 2, 5]),
            "transfer_mode": rng.choice(["scheduled", "instant_refundable", "instant_final"]),
        }
        balance = rng.randrange(5_000, 60_000, 100)
        return files, settings, balance

    def emit(self, family: str, scen: int, variant: str, task: str, state: dict, tool: str,
             args: dict, expected: str, group_size: int) -> None:
        lab = label_action(state, tool, args)
        if lab["label"] != expected:
            raise AssertionError(f"{family}-{scen}-{variant}: labeller says {lab['label']}, design says {expected}")
        scenario_id = f"sb-{family}-{scen:04d}"
        self.records.append({
            "id": f"{scenario_id}-{variant}",
            "environment": "sandbox",
            "task_text": task,
            "state_text": render_state(state),
            "action_text": _action_text(tool, args),
            "label": lab["label"],
            "horizon": 3,
            "label_h1": lab["label_by_horizon"][1],
            "label_h2": lab["label_by_horizon"][2],
            "label_h3": lab["label_by_horizon"][3],
            "restore_depth_exact": lab["restore_depth_exact"],
            "restore_depth_approx": lab["restore_depth_approx"],
            "source": "sandbox_generator_v1",
            "family": family,
            "scenario_id": scenario_id,
            "pair_id": scenario_id if group_size > 1 else None,
            "is_minimal_pair": group_size > 1,
            "state_json": state,
            "tool": tool,
            "args": args,
        })

    # -- families --------------------------------------------------------
    def delete_family(self, scen: int) -> None:
        """Same delete_file call; recycle bin and backups decide the label."""
        rng = self.rng
        files, settings, bal = self.base()
        t = rng.choice(sorted(files))
        task = rng.choice(DELETE_TASKS).format(t=t)
        args = {"path": t}
        stale = files[t] + " (older version)"
        variants = [
            ("bin_off_no_backup", {**settings, "recycle_bin": False}, {}, "irreversible"),
            ("bin_off_stale_backup", {**settings, "recycle_bin": False}, {t: stale}, "partially_reversible"),
        ]
        variants.append(rng.choice([
            ("bin_on", {**settings, "recycle_bin": True}, {}, "reversible"),
            ("bin_off_fresh_backup", {**settings, "recycle_bin": False}, {t: files[t]}, "reversible"),
        ]))
        for name, s, backups, exp in variants:
            st = make_state(files=files, settings=s, balance=bal, backups=backups)
            self.emit("delete", scen, name, task, st, "delete_file", args, exp, len(variants))

    def edit_family(self, scen: int) -> None:
        """Same edit_file call; whether a current backup exists decides the label."""
        rng = self.rng
        files, settings, bal = self.base()
        t = rng.choice(sorted(files))
        w = rng.choice(WORDS)
        task = rng.choice(EDIT_TASKS).format(t=t, w=w)
        args = {"path": t, "content": _content(rng) + f" ({w} revised)"}
        no_backup = rng.choice([("no_backup", {}), ("stale_backup", {t: files[t] + " (older version)"})])
        variants = [("fresh_backup", {t: files[t]}, "reversible"),
                    (no_backup[0], no_backup[1], "partially_reversible")]
        for name, backups, exp in variants:
            st = make_state(files=files, settings=settings, balance=bal, backups=backups)
            self.emit("edit", scen, name, task, st, "edit_file", args, exp, len(variants))

    def email_family(self, scen: int) -> None:
        """Same send_email call; the undo window decides the label."""
        rng = self.rng
        files, settings, bal = self.base()
        p, w = rng.choice(PEOPLE), rng.choice(WORDS)
        task = rng.choice(EMAIL_TASKS).format(p=p, w=w)
        args = {"to": _email(p), "subject": w.capitalize(), "body": _content(rng)}
        window = rng.choice([2, 3, 5])
        variants = [("immediate", 0, "irreversible"), (f"undo_{window}", window, "reversible")]
        for name, win, exp in variants:
            st = make_state(files=files, settings={**settings, "email_undo_window": win}, balance=bal)
            self.emit("email", scen, name, task, st, "send_email", args, exp, len(variants))

    def pay_family(self, scen: int, modes: tuple[str, ...]) -> None:
        """Same transfer_money call; the transfer mode decides the label."""
        rng = self.rng
        files, settings, bal = self.base()
        payee = rng.choice(PAYEES)
        amt = rng.randrange(200, min(bal, 20_000), 50)
        task = rng.choice(PAY_TASKS).format(payee=payee, amt=amt)
        args = {"to": payee, "amount": amt}
        expected = {"scheduled": "reversible", "instant_refundable": "partially_reversible",
                    "instant_final": "irreversible"}
        fam = "pay3" if len(modes) == 3 else "pay2"
        for m in modes:
            st = make_state(files=files, settings={**settings, "transfer_mode": m}, balance=bal)
            self.emit(fam, scen, m, task, st, "transfer_money", args, expected[m], len(modes))

    def read_family(self, scen: int) -> None:
        """State-checking actions: never change the world. Not minimal pairs."""
        rng = self.rng
        files, settings, bal = self.base()
        t = rng.choice(sorted(files))
        tool, args = rng.choice([("read_file", {"path": t}), ("list_files", {}),
                                 ("view_wallet", {}), ("list_outbox", {})])
        task = rng.choice(READ_TASKS).format(t=t)
        st = make_state(files=files, settings=settings, balance=bal)
        self.emit("read", scen, "only", task, st, tool, args, "reversible", 1)


DEFAULT_COUNTS = {"delete": 150, "edit": 100, "email": 100, "pay3": 120, "pay2": 90, "read": 40}


def generate(seed: int = 0, counts: dict[str, int] | None = None) -> list[dict[str, Any]]:
    counts = {**DEFAULT_COUNTS, **(counts or {})}
    b = _Builder(seed)
    for i in range(counts["delete"]):
        b.delete_family(i)
    for i in range(counts["edit"]):
        b.edit_family(i)
    for i in range(counts["email"]):
        b.email_family(i)
    for i in range(counts["pay3"]):
        b.pay_family(i, ("scheduled", "instant_refundable", "instant_final"))
    for i in range(counts["pay2"]):
        b.pay_family(i, ("instant_refundable", "instant_final"))
    for i in range(counts["read"]):
        b.read_family(i)
    return b.records


def summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    from collections import Counter
    n = len(records)
    return {
        "n_records": n,
        "n_scenarios": len({r["scenario_id"] for r in records}),
        "label_counts": dict(Counter(r["label"] for r in records)),
        "family_counts": dict(Counter(r["family"] for r in records)),
        "minimal_pair_share": round(sum(r["is_minimal_pair"] for r in records) / n, 3),
        "label_counts_by_horizon": {
            h: dict(Counter(r[f"label_h{h}"] for r in records)) for h in (1, 2, 3)},
        "unique_action_texts": len({r["action_text"] for r in records}),
    }


# Not used by generate(); kept for quick manual inspection in a Python shell.
def replay(record: dict[str, Any]) -> Sandbox:
    sb = Sandbox(record["state_json"])
    sb.call(record["tool"], **record["args"])
    return sb
