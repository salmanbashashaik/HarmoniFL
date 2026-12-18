# 17. Networked federation: hospitals as separate services

Until v0.6 every hospital was a Python object inside one program. From v0.7 each hospital can run as **its own process (or machine or container)** answering a small HTTP API, and a coordinator runs the study over the network. This is the "realistic scenario" layer from the discussion with Helen ([docs/14](14-meetings-and-next-steps.md)).

## Try it

```bash
bash scripts/network_demo.sh runs/network_demo 3     # 6 hospital processes + coordinator, DP epsilon = 3
cat runs/network_demo/run/report.md
```

On the development machine (2 CPU cores) this trains 10 national rounds over 6 hospital processes in about 11 seconds and moves about 0.65 MB in total.

By hand:

```bash
harmonifl build-synthetic --out runs/net --small               # 6 synthetic hospitals
harmonifl policy init --network runs/net/network               # one policy file per hospital
harmonifl node serve --network runs/net/network --hospital 1 --port 9101 --token T &
# ... one per hospital ...
harmonifl coordinate --nodes nodes.json --out runs/net/run --epsilon 3
```

`nodes.json` is a list of `{"url": "http://host:port", "token": "T"}`.

## What runs where

| Process | Holds | Code |
|---|---|---|
| Hospital node (one per hospital) | Its own OMOP database, its policy file, its own ledger | `harmonifl/node_service.py` |
| Coordinator | Node addresses, the study configuration, the network ledger, the released model | `harmonifl/coordinator.py` |

## Node API (`/v1`)

| Method and path | Returns | Policy check |
|---|---|---|
| `GET /info` | node id, hospital id, region, policy hash | — |
| `POST /dq` `{reference}` | quality-gate result (count checks as pass/fail only) | `dq_summary` |
| `POST /secagg/{context}/key` | a one-time X25519 public key for this context | context never used before |
| `POST /secagg/{context}/contribute` `{op, peers, args}` | the node's **masked** vector | group size ≥ `min_secagg_k`, plus the op's rule |
| `POST /normalize` `{mean, std}` | ok | — |
| `POST /train/setup` `{cfg}` | ok (the node calibrates its own DP noise) | — |
| `GET /train/epsilon` | the epsilon this hospital has spent | — |
| `POST /evaluate` `{weights, model}` | summary metrics on its test split | `stats` |
| `POST /count` `{query}` | a stratified count at the detail its policy allows | `counts`, count budget |

Secure-aggregation operations (`op`): `dq_reference` (death-share counts), `norm_stats` (sums, sums of squares, counts), `train` (one local training step from the given weights, returned as `(w_i − w_g)·n, n`), `val_loss` (validation loss sum and count).

## Secure aggregation over HTTP

1. The coordinator asks every member of a group for a public key for a fresh context.
2. It sends every member all of the group's public keys and the operation.
3. Each node derives a pairwise mask with every peer (X25519 + HKDF + ChaCha20), adds or subtracts it, returns the masked vector, and **deletes its private key**.
4. The coordinator adds the masked vectors; the masks cancel and only the group total remains.

Nodes refuse to reuse a context (reusing masks with different inputs would leak the difference) and refuse groups smaller than their policy's `min_secagg_k` (so a coordinator can't isolate one hospital by putting it in a group of one).

## Same answer as the simulator

`tests/test_network.py` runs the same network through the in-process simulator and through the HTTP nodes and checks that the trained weights agree to 1e-6, the best round is the same, and every hospital's epsilon matches, with and without DP. Everything measured in the simulator therefore carries over to the networked version.

## Each hospital's own record

Every node writes its own ledger (default: next to its database, `*.ledger.jsonl`): its policy hash at start-up, every masked vector it released (with the context and group size), every evaluation summary and count, its final epsilon, and every refusal. That is the hospital's audit trail, independent of the coordinator's.

## Containers

`Dockerfile` and `docker-compose.yml` (three hospitals + coordinator) are included but **have not been built yet**: the development environment has no Docker daemon. Building and running them is issue #8.

## Limits

- Authentication is a shared bearer token per node (issue #9); mTLS is the target.
- No dropout recovery: a node that disappears mid-round stalls it (issue #10).
- The coordinator is trusted to send the right group membership; nodes defend only against groups that are too small.
- Evaluation summaries are per hospital (pooled AUROC would need individual predictions to leave).
