# 20. Tutorial: your first hour with HarmoniFL

A step-by-step walkthrough for a new teammate: install, tests, the simulator demo, the networked demo, policies, a query and the ledger. Everything here uses **synthetic data on your own machine**; you need no PhysioNet credentials. Run every command from the repository root. After the install it takes about 10 minutes of waiting on 2 CPU cores, 5 of them in step 3.

## 1. Install

```bash
git clone https://github.com/salmanbashashaik/HarmoniFL.git && cd HarmoniFL
uv venv .venv --python 3.12 && source .venv/bin/activate     # or: python3 -m venv .venv
uv pip install -e ".[dev]"
ln -s ../../scripts/check_no_data.py .git/hooks/pre-commit    # the data guard
harmonifl --help
```

- **Linux without a GPU:** run `uv pip install torch --index-url https://download.pytorch.org/whl/cpu` before the third line, or you download the CUDA build of PyTorch (several GB). Both work. On macOS the default build is fine.
- **Flower or OpenDP:** if you install `flwr` or `opendp` later, put `"opacus>=1.6"` in the same command. Installing `flwr` on its own downgrades Opacus to 0.14, which breaks the package.
- **The data guard** is a pre-commit hook that refuses to commit anything that looks like patient data (`.csv`, `.parquet`, `.duckdb`, eICU or MIMIC table names, files over 2 MB). Read [CONTRIBUTING.md](../CONTRIBUTING.md) before you go near real data.

## 2. Run the tests

```bash
pytest -q                               # 124 tests, about 3 minutes
pytest -q tests/test_policy_query.py    # one file
```

| File | What it checks |
|---|---|
| `test_harmonize.py` | eICU and FHIR to OMOP, units, vocabulary |
| `test_dq_cohort.py` | the quality gate, the cohort and its labels |
| `test_privacy.py` | secure aggregation, DP-SGD, the ledger, the attacks |
| `test_network.py` | hospital nodes over HTTP give the simulator's model without DP and draw their own noise under DP; a study carries on without a node that dies; mutual TLS |
| `test_policy_query.py` | policy files, refusals, count queries |
| `test_dpsynth.py`, `test_cds.py` | E12's synthetic data; the CDS Hooks card |
| `test_figures.py`, `test_share.py`, `test_guard.py`, `test_docs.py` | figures, the shareable summary, the data guard, this tutorial's commands |

## 3. The simulator demo

```bash
harmonifl demo --out runs/demo    # about 5 minutes, 1 seed
```

One program plays 15 synthetic hospitals. It harmonises them to OMOP, runs the quality gate, trains every arm E1 to E12 and attacks its own models. Everything lands in `runs/demo/` (git ignores `runs/`):

| File | What it is |
|---|---|
| `results.md` | One row per arm: AUROC, the worst hospital's AUROC, calibration, ε; then E8 (faults and the gate) and the audits |
| `privacy_statement.md` | What was released and under which guarantee, generated from the ledger |
| `ledger.jsonl` | Every release: counts, statistics, models, synthetic data and audits |
| `figures/*.svg` | Privacy against utility, the arms, a reliability diagram per arm |
| `models/E7_eps3.npz` | The released DP model; `harmonifl serve --model runs/demo/models/E7_eps3.npz` runs the CDS Hooks service ([docs/11](11-cds-hooks.md)) |
| `network/` | The synthetic hospitals, one OMOP DuckDB file each |

In `results.md`, compare E1 (each hospital alone) with E3 and E5 (federated): federation helps, most of all at the worst hospital, and adding secure aggregation (E4 to E5) changes nothing. E7 shows the price of patient-level DP as ε shrinks. [docs/10](10-experiments-and-results.md) explains every arm.

## 4. The networked demo

```bash
bash scripts/network_demo.sh      # about 1 minute
cat runs/network_demo/run/report.md
```

This time every hospital is its own process. The script builds 6 synthetic hospitals, writes their policy files and certificates, starts one `harmonifl node serve` per hospital on ports 9101 to 9106, and runs `harmonifl coordinate` against them over mutual TLS with DP at ε = 3. The nodes stop when the script ends.

- `run/report.md`: the rounds, the mean and worst per-hospital AUROC, ε and the bytes moved.
- `node_1.log` to `node_6.log`: what each node printed.
- `network/h001/omop.ledger.jsonl` (one per hospital): the hospital's own record of every masked vector, share reveal and summary it released, independent of the coordinator's `run/ledger.jsonl`.

Without DP, the same network in the simulator gives the same model to 1e-6. With DP, as here, each node draws its own noise, so the model changes from run to run while ε stays the same (`test_network.py`). [docs/17](17-networked-federation.md) has the node API and how to start the processes by hand.

## 5. Policies

Each hospital writes down, in a file it controls, what may leave it. Build a small network to play with:

```bash
harmonifl build-synthetic --out runs/net --small    # 6 hospitals, about 15 seconds
harmonifl policy init --network runs/net/network
harmonifl policy show runs/net/network/policies/1.json
```

`policy show` validates the file and prints its SHA-256, which the ledger records as the rules in force. The fields are in [docs/18](18-policy-and-query.md). Now open two files in an editor:

- in `runs/net/network/policies/1.json`, set `"min_age_band_years": 20`;
- in `runs/net/network/policies/2.json`, set `"count_epsilon_budget": 0.15`.

Run `policy show` on `1.json` again: the hash has changed. Set `"min_cell": 0` in it and `policy show` stops with `invalid policy for hospital 1: min_cell must be >= 1`; put it back to 11.

## 6. A query

```bash
harmonifl query --network runs/net/network --group-by age_band,sex --age-band 10 --epsilon 0.1
```

Each hospital counts its own patients by sex and by 10-year age band, or its own minimum width if that is wider. It adds discrete Laplace noise (a whole number) to every cell, drops cells that come out below its `min_cell` of 11 and charges ε = 0.1 to its budget. The answer has two parts:

- `combined_by_age_band_width`: the cells added over the hospitals that answered at the same width. `10y` holds five hospitals; `20y` holds hospital 1, which widened the bands to its minimum of 20 years. A cell some hospital suppressed is missing that hospital's patients, so the sums are lower bounds.
- `refusals`: empty this time.

Run the same command again. Hospital 2 has now spent 0.1 of its 0.15, so it refuses: `"rule": "count_epsilon_budget", "reason": "spent 0.1 + 0.1 > budget 0.15"`. The others answer with new noise, so their counts change. Budgets are read back from the ledger, so a restart doesn't reset them.

## 7. Reading the ledger

Both queries were written to `runs/net/ledger.jsonl` (by default the ledger sits next to the network directory):

```bash
python - <<'EOF'
from harmonifl.ledger import Ledger
ledger = Ledger("runs/net/ledger.jsonl")
print("chain intact:", ledger.verify())
for e in ledger.entries():
    print(e["seq"], e["kind"], "hospital", e.get("node", e.get("hospital")), e.get("epsilon", e.get("reason")))
print(ledger.privacy_statement())
EOF
```

You should see 11 `dp_count` entries (6 from the first query, 5 from the second) and 1 `refusal`, and a privacy statement that reports a worst per-hospital total of ε = 0.20 and hospital 2's refusal. Each entry stores the hash of the one before, so an edit anywhere breaks the chain. Try it on a copy:

```bash
python - <<'EOF'
import json, pathlib
from harmonifl.ledger import Ledger
lines = pathlib.Path("runs/net/ledger.jsonl").read_text().splitlines()
first = json.loads(lines[0])
first["epsilon"] = 0.01                      # pretend the first count was cheaper
pathlib.Path("runs/net/edited.jsonl").write_text("\n".join([json.dumps(first)] + lines[1:]) + "\n")
print("edited copy intact:", Ledger("runs/net/edited.jsonl").verify())
EOF
```

It prints `edited copy intact: False`. The same `Ledger` reads the other ledgers you made: `runs/demo/ledger.jsonl` (model releases, synthetic releases and audits; `privacy_statement.md` is its statement), `runs/network_demo/run/ledger.jsonl` (the coordinator's; its `privacy_statement()` fails for now, [docs/13](13-known-gaps.md#privacy-doc)) and `runs/network_demo/network/h001/omop.ledger.jsonl` (hospital 1's own).

## Where next

- The code, layer by layer: [README](../README.md#what-is-built). The pipeline end to end: [docs/05](05-pipeline.md). Privacy: [docs/09](09-privacy.md).
- What's missing or weak: [docs/13](13-known-gaps.md). Open work: the [issues](https://github.com/salmanbashashaik/HarmoniFL/issues).
- Real eICU only on your own machine, with your own credentials, never with an AI assistant: [docs/12](12-real-eicu-runbook.md).
- Clean up with `rm -rf runs/`.
