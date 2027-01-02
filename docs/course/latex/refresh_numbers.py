"""Refresh the report tables from the repository's synthetic Markdown summaries."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"


def rows(text):
    for line in text.splitlines():
        if line.startswith("| "):
            yield [cell.strip().replace("**", "") for cell in line.strip("|").split("|")]


def one(items):
    # Reject missing or ambiguous matches before replacing the previous report data.
    item, = items
    return item


def interval(cell):
    mean, low, high = re.findall(r"[+-]?\d+\.\d+", cell)
    return [round(float(value) * 1000) for value in (mean, low, high)]


def generate():
    study = list(rows((RESULTS / "calibration_study_synthetic.md").read_text(encoding="utf-8")))
    sizes = (RESULTS / "calibration_size_and_clipping.md").read_text(encoding="utf-8")
    transfer = list(rows((HERE.parent / "report.md").read_text(encoding="utf-8")))
    lines = ["% Derived from synthetic aggregate tables. See README.md."]

    def add(key, value):
        lines.append("\\newcommand{\\" + key + "}{" + str(value) + "}")

    def table(key, data):
        add(key, "%\n" + "\n".join(" & ".join(row) + r" \\" for row in data) + "%\n")

    def find(model, setting):
        return one(row for row in study if row[:2] == [model, setting])

    models = [
        ("local-only", "Local only"),
        ("federated, no DP", "Federated reference"),
        ("federated, clipping only", "Clipping only"),
        *((f"federated, eps={e}", rf"Private, $\varepsilon={e}$") for e in (8, 3, 1)),
    ]
    primary, points = [], []
    for model, label in models:
        raw, site = find(model, "raw"), find(model, "site")
        primary.append([label, raw[2], raw[4], site[4], "$" + raw[7] + "$"])
    table("PrimaryRows", primary)
    for y, (model, _) in zip((73, 53, 33, 13), models[2:], strict=True):
        row = find(model, "all")
        points.append("/".join(map(str, [y, *interval(row[2]), *interval(row[4])])))
    add("PairedRows", ",".join(points))
    row = find("federated, eps=3", "all")
    raw_gap, after_gap = interval(row[2])[0], interval(row[4])[0]
    add("RawGap", f"{raw_gap / 1000:.3f}")
    add("AfterGap", f"{after_gap / 1000:.3f}")
    add("ClosedGap", round(100 * (1 - after_gap / raw_gap)))

    replication = []
    for heading, label, key in [("Larger", "Larger", "LargeShares"), ("Small", "Smaller", "SmallShares")]:
        section = sizes.split("## " + heading + " hospitals,", 1)[1].split("\n## ", 1)[0]
        line = one(s for s in section.splitlines() if s.startswith("Share of the raw"))
        shares = re.findall(r"-?\d+(?=%)", line.replace("−", "-"))
        if len(shares) != 5:
            raise ValueError("Expected five networks per group in Figure 3")
        add(key, ",".join(shares))
        for clip in ("1", "5"):
            row = one(r for r in rows(section) if r[0] == f"ε = 3, C = {clip}")
            replication.append([label, clip, *["$" + c.split()[0] + "$" for c in row[1:4]]])
    table("RepRows", replication)
    # Fixed hospitals, ten rounds, private learning rate 0.25 against 0.10.
    minus = lambda s: s.replace("−", "-")  # noqa: E731
    schedule = {}
    for r in rows(sizes):
        if len(r) < 6 or r[1] not in ("0.25", "0.1") or r[2].split()[0] != "10":
            continue
        if "/" in r[3]:  # networks 102 and 103 share a row
            for seed, gap, share in zip(("102", "103"), r[5].split(" / "), r[6].split(" / "), strict=True):
                schedule[r[0], seed, r[1]] = gap, minus(share)
        else:
            schedule[r[0], "101", r[1]] = r[4], minus(r[5])
    data = []
    for group, label in (("Larger", "Larger"), ("Small", "Smaller")):
        for seed in ("101", "102", "103"):
            (gap, share), (low_gap, low_share) = (schedule[group, seed, lr] for lr in ("0.25", "0.1"))
            data.append([label, seed, *("$" + s.replace("%", r"\%") + "$" for s in (share, low_share, gap, low_gap))])
    table("ScheduleRows", data)
    handoff = []
    for key, label in [("first", "A, three epochs"), ("first_longer", "A, six epochs"),
                       ("continued", "A then B, three epochs each")]:
        row = one(r for r in transfer if r[1].strip(chr(96)) == key)
        handoff.append([label, row[2], row[3]])
    table("HandoffRows", handoff)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    (HERE / "results/numbers.tex").write_text(generate(), encoding="utf-8", newline="\n")
