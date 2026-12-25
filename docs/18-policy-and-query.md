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
  "allowed_outputs": ["dq_summary", "counts", "stats", "masked_updates", "model"]
}
```

| Field | Meaning | Enforced in |
|---|---|---|
| `participate` | Take part in studies at all | everything |
| `min_cell` | Smallest count that may be released | feasibility counts, query answers, a node's evaluation summary (test-set size and death rate) |
| `count_epsilon_budget` | Total ε for count queries, across restarts (read back from the ledger) | feasibility counts, query answers |
| `require_dp_training` | Refuse training runs without DP | training |
| `max_training_epsilon` | Largest per-run ε accepted (`null` = any). It is checked against the target ε the coordinator sends, not against the δ, noise multiplier or number of training requests that set the noise ([docs/13](13-known-gaps.md#privacy-doc)) | training |
| `min_secagg_k` | Smallest secure-aggregation group this hospital joins | training, and every secure sum on a node |
| `min_age_band_years` | Narrowest age band a query answer may use | query answers |
| `allowed_outputs` | Which kinds of release are allowed | everything |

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

A researcher asks for a count of the cohort broken down by `age_band`, `sex` and/or `died`.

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

## How Topics 1 and 2 build on this

- **Topic 1 (Krish, issue #15):** this version is data-independent: it uses the requested detail or the policy minimum. Topic 1's assistant would choose *the least detailed answer that still answers the researcher's stated question*, e.g. "10-year bands are enough to compare under-65s with over-65s".
- **Topic 2 (Hrutil, issue #16):** generalisation here is only age bands. Topic 2 would generalise codes along concept hierarchies (needs Athena, issue #17), respect per-patient consent, and formally verify that each generalised value is a valid ancestor of the original.

## Tests

`tests/test_policy_query.py`: validation and hashing, training refusals, the count budget surviving restarts, strictest-wins settings, suite filtering, policy-aware feasibility counts, age-band widening with suppression, and fresh noise for every query answer and feasibility count.
