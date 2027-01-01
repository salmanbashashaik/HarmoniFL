"""Append-only, hash-chained privacy ledger (JSON lines).

Every release that touches patient data gets an entry: DP counts, non-DP statistics, model
releases (epsilon, delta, accountant, unit of privacy, sigma, q, steps, tuning runs) and audit
results. Each entry stores the hash of the previous one, so silent edits are detectable.
The report's privacy statement is generated from this file, not written by hand.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
import pathlib
import threading
import time


def _digest(entry: dict) -> str:
    body = {k: v for k, v in entry.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def count_node(node) -> str:
    """Match numeric registry IDs with their suite spelling, preserving custom IDs."""
    key = str(node)
    if key.isdecimal() and str(int(key)) == key:
        return f"h{int(key):03d}"
    return key


class Ledger:
    def __init__(self, path: str | pathlib.Path, *, read_only: bool = False):
        self._lock = threading.RLock()
        self.path = pathlib.Path(path)
        self.read_only = read_only
        if not read_only:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.touch()

    def entries(self) -> list[dict]:
        with self._lock:
            return [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    def append(self, kind: str, **fields) -> dict:
        # The node also appends count, policy and refusal entries from other HTTP threads.
        with self._lock:
            if self.read_only:
                raise PermissionError("Cannot append to a read-only ledger")
            prev = self.entries()
            entry = {"seq": len(prev), "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": kind, **fields,
                     "prev_hash": prev[-1]["hash"] if prev else "genesis"}
            entry["hash"] = _digest(entry)
            with open(self.path, "a") as f:
                f.write(json.dumps(entry, default=str) + "\n")
                if kind == "dp_training":
                    # Propagate failures before the node releases the update.
                    f.flush()
                    os.fsync(f.fileno())
            return entry

    def verify(self) -> bool:
        prev = "genesis"
        for e in self.entries():
            if e["prev_hash"] != prev or _digest(e) != e["hash"]:
                return False
            prev = e["hash"]
        return True

    def privacy_statement(self, shareable: bool = False) -> str:
        """shareable=True leaves out what one hospital's own values can be read from: the range of noise
        multipliers and the most steps (both follow from training-set sizes), and entries naming a hospital."""
        es = self.entries()
        lines = ["# Privacy statement (generated from the ledger)", "",
                 f"Ledger integrity: {'verified' if self.verify() else 'BROKEN - entries were modified'} "
                 f"({len(es)} entries).", ""]
        models = [e for e in es if e["kind"] == "model_release"]
        audits = {}
        for e in es:
            if e["kind"] == "audit":
                audits.setdefault(e["artifact_id"], []).append(e)
        lines.append("## Model releases")
        for m in models:
            if m.get("mechanism") == "dp_synthetic":
                lines.append(f"- `{m['artifact_id']}`: ({m['epsilon_max']:.2f}, {m['delta']:g})-DP per hospital "
                             f"for its one synthetic-data release; unit of privacy: {m['unit_of_privacy']}; "
                             f"{m['accountant']}; noise multiplier {m['noise_multiplier']:.2f} on L2 sensitivity "
                             f"{m['sensitivity_l2']:.2f}. Training on the synthetic rows is post-processing.")
            elif m.get("epsilon_max") is not None and any(m.get(k) is None for k in ("sigma_min", "sigma_max", "steps_max")):
                lines.append(f"- `{m['artifact_id']}`: local training epsilon {m['epsilon_max']:.2f}. "
                             "Noise and step details unavailable in the coordinator log.")
            elif m.get("epsilon_max") is None:
                lines.append(f"- `{m['artifact_id']}`: **no differential privacy** "
                             f"(mode={m.get('mode')}, {m.get('aggregation')}).")
            else:
                lines.append(
                    f"- `{m['artifact_id']}`: ({m['epsilon_max']:.2f}, {m['delta']:g})-DP per hospital; unit of "
                    f"privacy: {m['unit_of_privacy']}; accountant: {m['accountant']}; "
                    + ("" if shareable else f"noise multiplier {m['sigma_min']:.2f}-{m['sigma_max']:.2f}; ")
                    + f"clipping C={m['max_grad_norm']}; "
                    + ("" if shareable else f"{m['steps_max']} steps max; ")
                    + f"private training runs: {m.get('tuning_runs', 1)}"
                    + (f" (hyperparameters chosen on a {m['tuned_on']})" if "proxy" in m.get("tuned_on", "") else "")
                    + "."
                    + (f" Each private tuning run spent this budget, so by basic composition the total is at most "
                       f"{m['tuning_runs'] * m['epsilon_max']:.1f}." if m.get("tuning_runs", 1) > 1 else ""))
            for a in audits.get(m["artifact_id"], []):
                lines.append(f"  - audit `{a['test']}`: {json.dumps(a['result'], default=str)}")
        counts = [e for e in es if e["kind"] == "dp_count"]
        if counts:
            per_node: dict[str, float] = {}
            for c in counts:
                node = count_node(c["node"])
                per_node[node] = per_node.get(node, 0.0) + c["epsilon"]
            lines += ["", "## Federated analytics",
                      f"- {len(counts)} DP count releases (discrete Laplace, sensitivity 1, small cells suppressed); "
                      f"worst per-hospital total epsilon by basic composition: {max(per_node.values()):.2f}."]
        pols = [e for e in es if e["kind"] == "policy"]
        if pols and shareable:
            lines += ["", f"Hospital policies in force: {len(pols)}."]
        elif pols:
            lines += ["", "## Hospital policies in force",
                      *[f"- hospital {e['hospital']}: policy `{e['policy_hash'][:12]}`" for e in pols]]
        refused = [e for e in es if e["kind"] == "refusal"]
        if refused and shareable:
            lines += ["", f"Requests refused by hospital policy: {len(refused)}."]
        elif refused:
            lines += ["", "## Requests refused by hospital policy",
                      *[f"- hospital {e['hospital']} refused {e.get('request', 'a request')} "
                        f"({e['rule']}): {e['reason']} · policy `{e.get('policy_hash', 'unrecorded')}`" for e in refused]]
        releases = [e for e in es if e["kind"] == "synthetic_release"]
        if releases:
            totals, deltas = {}, {}
            for e in releases:
                h = count_node(e["hospital"])
                totals[h] = totals.get(h, 0.0) + e["epsilon"]
                deltas[h] = deltas.get(h, 0.0) + e.get("delta", 0.0)
            lines += ["", "## Synthetic releases",
                      f"- {len(releases)} synthetic releases. Maximum cumulative epsilon within one site "
                      f"is {max(totals.values()):.4g}. Maximum cumulative delta within one site "
                      f"is {max(deltas.values()):.4g}. Cross-site overlap and evaluation excluded."]
        # Each charge already includes earlier updates. Never add cumulative bounds.
        latest = {e["node"]: e for e in es if e["kind"] == "dp_training"}
        if latest:
            lines += ["", "## Network training",
                      f"- Maximum cumulative training epsilon per hospital: "
                      f"{max(e['epsilon'] for e in latest.values()):.4g} "
                      f"at delta {max(e['delta'] for e in latest.values()):g}."]
        events = [e for e in es if e["kind"] == "release"]
        if events:
            lines += ["", "## Node releases"]
            for what, n in Counter(e["what"] for e in events).items():
                lines.append(f"- {what}: {n}")
            for e in events:
                if e.get("epsilon") is not None:
                    lines.append(f"- {e['what']} reported epsilon {e['epsilon']:.4g}.")
        nondp = [e for e in es if e["kind"] == "stats_release"]
        if nondp:
            lines += ["", "## Releases WITHOUT differential privacy",
                      *[f"- {e['what']} (protected by {e['protection']})" for e in nondp]]
        return "\n".join(lines) + "\n"
