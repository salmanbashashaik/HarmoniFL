"""Run python scripts/cost_report.py results.json [ledger.jsonl] locally."""
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean


def render(data, events=None):
    groups = defaultdict(list)
    for row in data["rows"]:
        groups[row["experiment"]].append(row)
    rates = [c["value"] for site in data.get("dq", {}).values() for c in site["checks"]
             if c["name"] == "mapping_coverage_rows" and c.get("value") is not None]
    excluded = data.get("gate_excluded")
    refused = None if events is None else sum(e["kind"] == "refusal" and e.get("request") == "stratified_count"
                                             for e in events)
    lines = ["# Study costs", "", "| Arm | Runs | Mean AUROC | Max ε per run | Mean uploaded B | Mean seconds |",
             "|---|---:|---:|---:|---:|---:|"]
    for arm, rows in sorted(groups.items()):
        def fmt(key, statistic=mean):
            values = [r.get(key) for r in rows]
            return "n/a" if None in values else f"{statistic(values):.5g}"
        lines.append(f"| {arm} | {len(rows)} | {fmt('auroc')} | {fmt('epsilon_max', max)} | "
                     f"{fmt('bytes_up')} | {fmt('seconds')} |")
    lines += ["", f"- Mean available site mapping coverage by row is {mean(rates):.2%}." if rates
              else "- Mapping coverage unavailable.",
              f"- Sites excluded by the quality gate — {len(excluded) if excluded is not None else 'n/a'}",
              f"- Stratified count refusals in the supplied ledger — {refused if refused is not None else 'n/a'}",
              "", "Prepare local schemas and mappings, run quality checks, then time each fit. "
              "Central pooling requires permission to transfer rows. Federated training needs a coordinator. "
              "Synthetic pooling requires a generator and a release budget at each site.",
              "", "Times and uploads use the runner's instrumented scope. Suite counters omit raw central "
              "transfers, setup, downloads and transport overhead. Zero logged bytes can mean unmetered. "
              "Epsilon covers a specific release or training run only. Missing values imply no guarantee. "
              "Compare arms only within the same runner and split."]
    return "\n".join(lines)


if __name__ == "__main__":
    ledger = [json.loads(line) for line in Path(sys.argv[2]).read_text().splitlines() if line.strip()] if len(sys.argv) > 2 else None
    print(render(json.loads(Path(sys.argv[1]).read_text()), ledger))
