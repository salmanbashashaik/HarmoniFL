# 4. Architecture

## Who runs what

There are separate hospitals. Each one would install one piece of software, the **HarmoniFL node**, inside its firewall next to its existing EHR. The network running the study (for example a university or a health network) operates the **regional aggregators** and the **national coordinator**.

```mermaid
flowchart TB
  subgraph H["One hospital, inside its firewall"]
    EHR["Hospital EHR<br/>(already in use)"]
    AD["Data adapter<br/>OMOP + quality check"]
    TR["Local trainer<br/>DP-SGD"]
    RC["Risk card service<br/>CDS Hooks"]
    SC["Steward console<br/>(planned)"]
    EHR --> AD --> TR
    EHR <--> RC
    TR -- final model --> RC
  end
  RA["Regional aggregator<br/>sees masked sums only"]
  OH["Other hospitals<br/>same node installed"]
  NC["National coordinator<br/>combines regions each round"]
  ST["Study team<br/>sets task and privacy budget"]
  TR <-- "masked update / new model" --> RA
  OH <--> RA
  RA <--> NC
  ST --> NC
```

The only connection that leaves a hospital is the trainer's link to its region: masked updates out, the combined model back. Pass/fail quality results and noisy counts also leave, as described in the [pipeline](05-pipeline.md).

## Who uses which part

| Person | Uses | What they do |
|---|---|---|
| Hospital IT | The node | Installs it once and points it at an export from the EHR (eICU-style tables or FHIR R4) |
| Privacy officer / data steward | Steward console (planned) and the ledger | Approves each study, reads what was released and how much privacy budget was spent |
| Clinician | Risk card | Sees the risk inside the EHR they already use; doesn't need to know FL exists |
| Study team | Coordinator | Picks what to predict, the cohort, the model and the privacy budget |

So the product has two parts: the node each hospital installs, and the coordinator the network runs.

## Hierarchy

- **Hospital → region → nation**, following eICU's US census regions (Midwest, Northeast, South, West). Hospitals with an unknown region go into their own group.
- **Regional rounds:** each national round can run several regional rounds first (HierFAVG). `region_rounds` controls this.
- **Thin regions:** secure aggregation needs at least `min_k` hospitals in a group (default 3). A thin region is either merged into the smallest neighbouring group (`thin_policy="merge"`) or kept and flagged (`"keep"`). E9 compares the two.

## Module map

| Box in the diagram | Code |
|---|---|
| Data adapter | `harmonifl/adapters/eicu.py`, `harmonifl/adapters/fhir.py`, `harmonifl/omop.py`, `harmonifl/vocab.py`, `harmonifl/mappings/` |
| Quality check | `harmonifl/dq.py` |
| Dataset builder | `harmonifl/cohort.py` |
| Local trainer | `harmonifl/fl.py` (`Node`, `local_train`), `harmonifl/dp.py` |
| Regional aggregator | `harmonifl/secagg.py`, `harmonifl/fl.py` (`make_groups`, `run`) |
| National coordinator | `harmonifl/fl.py` (`run`), `harmonifl/analytics.py`, `harmonifl/experiments.py` |
| Ledger | `harmonifl/ledger.py` |
| Risk card service | `harmonifl/cds.py` |
| Hospital node service (networked) | `harmonifl/node_service.py` |
| Networked coordinator | `harmonifl/coordinator.py` |
| Policy layer | `harmonifl/policy.py` |
| Query layer | `harmonifl/query.py` |
| Audits (outside the federation) | `harmonifl/audit/` |
| Synthetic hospitals | `harmonifl/synth.py`, `harmonifl/network.py` |

## What's real today and what isn't

There are two ways to run it:

- **Simulator** (`harmonifl suite`): one program; each "hospital" is its own DuckDB file plus a Python `Node` object. All experiments E1–E11 run here.
- **Networked** (since v0.7, `harmonifl node serve` + `harmonifl coordinate`): each hospital is its own HTTP service with its own policy file and ledger; the coordinator trains over the network (mutual TLS) with secure aggregation (X25519, HKDF, ChaCha20 masks). Without DP it reproduces the simulator's model to 1e-6; under DP each node draws its own noise from fresh randomness, so only ε matches. See [docs/17](17-networked-federation.md).

| Built | Not built yet |
|---|---|
| eICU and FHIR adapters to OMOP | Containers on separate machines (CI runs four hospitals and a coordinator in containers on one machine) |
| Per-hospital OMOP databases | Steward console |
| Data-quality gate | Certificate signing requests and revocation (mutual TLS uses one local CA that makes every key) |
| Cohort and features | Real EHR integration (the CDS service is tested with synthetic FHIR requests) |
| Patient-level DP training | Topic 1 and Topic 2 on top of the query and policy layers |
| Per-tier secure aggregation with dropout recovery, in process and over HTTP | |
| Hospital node services and a networked coordinator, with mutual TLS; a study carries on without a node that stops answering | |
| Per-hospital policy files with enforcement | |
| Policy-aware stratified count queries | |
| Ledger (network-wide and per hospital) and privacy statement | |
| Audits | |
| CDS Hooks risk card service | |

The coordinator and hospital services have exchanged updates on one computer. In a separate [three-laptop rehearsal](course/handoff.md), operators copied synthetic checkpoints between machines for sequential training and evaluation. Those files contained unprotected weights. The team has yet to demonstrate live federated rounds across machines or a deployment in a hospital.
