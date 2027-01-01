# 18. Policy and query layers

The "express policy" idea from the discussion with Helen: each hospital states its own rules in a file it controls, and every request is checked against them. Refusals are explicit and logged, never silent.

## Policy files (`harmonifl/policy.py`)

One JSON file per hospital, `NETWORK/policies/<hospital_id>.json`:

```json
{
  "hospital_id": "7",
  "participate": true,
  "min_cell": 11,
  "count_epsilon_budget": 1.0,
  "require_dp_training": false,
  "max_training_epsilon": null,
  "min_secagg_k": 3,
  "min_age_band_years": 5,
  "allowed_outputs": ["dq_summary", "counts", "diagnosis_counts", "stats", "masked_updates", "model"]
}
```

| Field | Meaning | Enforced in |
|---|---|---|
| `participate` | Take part in studies at all | everything |
| `min_cell` | Smallest count that may be released | feasibility counts, query answers, a node's evaluation summary (test-set size and death rate) |
| `count_epsilon_budget` | Total ε for count queries, across restarts (read back from the ledger) | feasibility counts, query answers |
| `require_dp_training` | Refuse training runs without DP | training |
| `max_training_epsilon` | Maximum cumulative ε for network training at this hospital across setups and restarts. A cap requires DP. A null cap leaves the total unrestricted. | training |
| `min_secagg_k` | Smallest secure-aggregation group this hospital joins | training, and every secure sum on a node |
| `min_age_band_years` | Narrowest age band a query answer may use | query answers |
| `allowed_outputs` | Which kinds of release are allowed. A count by diagnosis needs both `counts` and `diagnosis_counts` | everything |

```bash
harmonifl policy init --network runs/net/network     # defaults for every hospital
harmonifl policy show runs/net/network/policies/7.json   # validate and print its SHA-256
```

Unknown fields and invalid values are rejected. The SHA-256 of the canonical JSON is recorded in the ledger, so every release can be traced to the rules in force.

### Where policies are enforced

- **Simulator (`harmonifl suite`)**: if `NETWORK/policies/` exists, hospitals whose policy refuses an arm (e.g. ε = 8 when their maximum is 3) sit that arm out, `min_k` is raised to the strictest hospital's minimum, and refusals appear in `results.json` and the privacy statement. E1 (local only) and E2 (pooled) are simulation baselines and are not checked: nothing leaves a hospital in E1, and E2 would need raw rows to leave.
- **Networked nodes**: each node checks its own policy on every request (see [docs/17](17-networked-federation.md)).
- **Network-wide settings** (`network_settings`): the strictest hospital wins for the smallest releasable count, the secure-aggregation group size and the age-band width.

## Query layer v0 (`harmonifl/query.py`)

A researcher asks for a count of the cohort broken down by `age_band`, `sex`, `died` and/or one [diagnosis](#counts-by-diagnosis).

```bash
harmonifl query --network runs/net/network --group-by age_band,sex --age-band 10 --epsilon 0.1
```

Each hospital:

1. charges the query to its count budget (or refuses);
2. widens the age bands to its own minimum if the request was finer ("widened from 5 to the hospital's minimum of 20 years");
3. adds discrete Laplace noise to every cell (each patient is in exactly one cell, so the table costs ε in total), drawn from fresh operating-system randomness for every answer by an exact integer sampler ([docs/09](09-privacy.md#federated-analytics-analyticspy));
4. suppresses cells below its `min_cell`;
5. says which level it used and why.

The coordinator adds cells only between hospitals that answered at the same age-band width and reports the others separately, plus any refusals.

**Combined counts are not distinct patients.** Someone treated at several hospitals is counted at each of them, and the query cannot correct for it, because each hospital sees only its own records. When more than one hospital answers, the result says so in `overlap_warning`. Real hospital networks have the same problem ([Weber 2013](https://doi.org/10.1136/amiajnl-2012-001299)). `harmonifl crosssite-check` counts the eICU patients with stays at more than one hospital.

**Detailed tables can't be added up.** An empty cell can show noise as patients, and a small group can be hidden, so totals read from a table with many small cells can be far off in either direction. On 22 synthetic hospitals with 837 deaths, a table split only by outcome shows 835 on average at ε = 0.1. 5-year ages by sex and outcome shows 2,887, and only 8 at ε = 1 ([results](results/count-detail.md)). When the cells hold too few patients on average, `detail_warning` says so for the combined table and `too_detailed` for each hospital. The remedy is to ask for less detail.

The last age band is open-ended and starts at 90, or at the last multiple of the band width before it (80 for 20-year bands). eICU records every age over 89 as 90, so later bands could only show noise.

### Counts by diagnosis

`--diagnosis` takes one of 16 [broad groups](06-harmonisation.md#diagnoses-16-broad-groups), such as `sepsis`, `heart_failure` or `diabetes`. It works in two ways:

```bash
# Only patients with sepsis: how many died?
harmonifl query --network runs/net/network --diagnosis sepsis --group-by died

# Patients with sepsis next to everyone else
harmonifl query --network runs/net/network --diagnosis sepsis --group-by diagnosis,died
```

A diagnosis counts if it was recorded during the patient's first ICU stay. Each patient is still in at most one cell, so the noise and the privacy cost stay the same.

- **"No sepsis recorded" doesn't mean no sepsis.** Hospitals differ in how much they record, and `diagnosis_warning` says so. `--diagnosis any --group-by diagnosis` shows how many patients have any diagnosis at all.
- **One diagnosis for each query.** The groups overlap, so a table with several of them would count some patients more than once.
- **Each hospital decides.** New policy files allow `diagnosis_counts`. Files written before it existed don't list it, so those hospitals refuse until they add it. A refusal costs no budget.
- **A hospital without a policy file allows them**, as it does everything else, and so does one whose file leaves `allowed_outputs` out. The new default changes the SHA-256 of their policy, so their data steward has to approve each study again.
- **A hospital without diagnosis data refuses** with `no_diagnoses`. Networks built before diagnoses were added have none, so build them again.

## How Topics 1 and 2 build on this

- **Topic 1 (Krish, issue #15):** the query itself uses the requested detail or the policy minimum. The [count preview](count-preview.md) reads a researcher's question and proposes *the least detailed table that still answers it*, e.g. two age bands split at 65 to compare patients under 65 with everyone older. 10-year bands would not do, because 60-69 mixes the two groups. We scored it on [questions that other people wrote](results/count-preview.md).
- **Topic 2 (Hrutil, issue #16):** generalisation here is only age bands. Topic 2 would generalise codes along concept hierarchies (needs Athena, issue #17), respect per-patient consent, and formally verify that each generalised value is a valid ancestor of the original.

## Tests

`tests/test_policy_query.py`: validation and hashing, training refusals, the count budget surviving restarts, strictest-wins settings, suite filtering, policy-aware feasibility counts, age-band widening with suppression, the warnings on combined counts, and fresh noise for every query answer and feasibility count. `tests/test_query_contract.py`: the last age band and the limit behind `too_detailed`. `tests/test_diagnosis_counts.py`: counts by diagnosis against counts taken from the source tables in another way, and who may refuse them.

## Hospital training budget

Run one hospital process per ledger. The node fixes δ at 1e-5, ignores incoming noise overrides and
calibrates the noise multiplier for the proposed plan. Each update is checked against the hospital cap
using Opacus RDP composition over the history of sampling rates, noise multipliers and step counts.
The declared round count calibrates noise. The cumulative budget determines whether another update is allowed.

The node rejects a setup without DP when policy requires it or sets a cap. A refused setup leaves the
last valid configuration intact. The epsilon endpoint reports recorded DP spending even before a fresh
setup after restart. A later nonprivate run cannot claim that bound.

Before releasing the update, the node flushes its dp_training entry and calls fsync. A failed sync
withholds the update. If the entry remains readable, the node counts it conservatively.
An interrupted aggregation may therefore
consume budget even if no global model is produced. Keep the same ledger and node identity across restarts.
The accounting covers DP training updates recorded since installation. Older logs lack the required history.
Do not treat this as a guarantee for earlier runs, nonprivate releases, counts or validation statistics.
Ledger deletion, rollback and multiple processes writing the same ledger are outside this guarantee.
