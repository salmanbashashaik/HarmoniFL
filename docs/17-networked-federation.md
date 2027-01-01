# 17. Networked federation: hospitals as separate services

Until v0.6 every hospital was a Python object inside one program. From v0.7 each hospital can run as **its own process (or machine or container)** answering a small HTTP API, and a coordinator runs the study over the network. This is the "realistic scenario" layer from the discussion with Helen ([docs/14](14-meetings-and-next-steps.md)).

## Try it

```bash
bash scripts/network_demo.sh runs/network_demo 3     # 6 hospital processes + coordinator over mutual TLS, DP epsilon = 3
cat runs/network_demo/run/report.md
```

On the development machine (2 CPU cores) this trains 10 national rounds over 6 hospital processes in about 10 seconds and moves about 2.3 MB of request and response bodies in total. Most of that is the encrypted Shamir shares of secure aggregation, which outweigh this small model's updates.

By hand:

```bash
harmonifl build-synthetic --out runs/net --small               # 6 synthetic hospitals
harmonifl policy init --network runs/net/network               # one policy file per hospital
harmonifl pki init --network runs/net/network --out runs/net/pki   # certificates for mutual TLS
harmonifl node serve --network runs/net/network --hospital 1 --port 9101 \
  --tls-cert runs/net/pki/hospital-1.pem --tls-key runs/net/pki/hospital-1.key --tls-ca runs/net/pki/ca.pem &
# ... one per hospital ...
harmonifl coordinate --nodes runs/net/nodes.json --out runs/net/run --epsilon 3
```

`nodes.json` is a list of `{"url": "https://host:port", "ca": "pki/ca.pem", "cert": "pki/coordinator.pem", "key": "pki/coordinator.key"}`, with paths relative to `nodes.json`; add `"token": "T"` for a node started with `--token T`. A node started without the TLS flags serves plain HTTP, and its entry is just `{"url": "http://host:port", "token": "T"}`.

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
| `POST /secagg/{context}/key` | one-time X25519 public keys for this context: one for masks, one for encrypting shares | context never used before |
| `POST /secagg/{context}/shares` `{keys, t}` | the node's Shamir shares, each **encrypted** to the member that will hold it | t is a majority of the group |
| `POST /secagg/{context}/contribute` `{op, shares, args}` | the node's **double-masked** vector | group size ≥ `min_secagg_k`, plus the op's rule |
| `POST /secagg/{context}/reveal` `{survivors}` | the shares that remove the survivors' self-masks and the dropped members' masks | survivors ≥ `min_secagg_k` and ≥ t |
| `POST /normalize` `{mean, std}` | ok | — |
| `POST /train/setup` `{cfg}` | ok (the node calibrates its own DP noise) | — |
| `GET /train/epsilon` | the epsilon this hospital has spent | — |
| `POST /evaluate` `{weights, model}` | summary metrics on its test split; its size and death rate only if its test deaths and survivors are each 0 or at least `min_cell` | `stats` |
| `POST /count` `{query}` | a stratified count at the detail its policy allows, with fresh noise (a seed in the request is ignored) | `counts`, count budget |

Secure-aggregation operations (`op`): `dq_reference` (death-share counts), `norm_stats` (sums, sums of squares, counts), `train` (one local training step from the given weights, returned as `(w_i − w_g)·n, n`), `val_loss` (validation loss sum and count).

## Secure aggregation over HTTP

The double-masking protocol of [docs/09](09-privacy.md#dropped-hospitals-double-masking), in four calls per node:

1. **Keys.** For a fresh context, each node makes two X25519 key pairs (one for masks, one for encrypting shares) and a self-mask seed, and returns the two public keys.
2. **Shares.** The coordinator sends every node the group's public keys and the threshold t, a majority of the group. Each node splits its mask key and its seed into t-of-n Shamir shares and returns each one encrypted to its holder (ChaCha20-Poly1305 under a key from the pair's encryption keys). The coordinator relays them unread.
3. **Contribute.** Each node gets the shares addressed to it and the operation, computes its vector, adds its pairwise masks (X25519 + HKDF + ChaCha20) and its self-mask, and returns the masked vector. The members whose shares it received, plus itself, are the group it masks with.
4. **Reveal.** The coordinator tells the nodes that sent a vector who the survivors are. Each returns its share of every survivor's seed and of every dropped member's mask key, never both for one member, and **deletes the round**. The coordinator adds the masked vectors and removes the masks; only the survivors' total remains.

A node that stops answering at any step drops out of that round. If at least t nodes send vectors and reveal, the result is the exact sum over the nodes that sent vectors; otherwise the round fails. `test_secure_sum_over_http_survives_a_node_killed_mid_round` runs five nodes as real HTTP servers and shuts one down after the share round: the sum equals the other four's exactly.

The study as a whole carries on too. Once a call can't reach a node, the coordinator leaves that node out of everything that follows: its quality-gate verdict, normalisation, the remaining rounds, its epsilon and its evaluation. It doesn't take the node back even if it returns. The study finishes with the others as long as every secure sum keeps its threshold and every hospital's `min_secagg_k`; otherwise it stops, just as a single round does. The report and the coordinator's `model_release` ledger entry name the nodes that dropped. A dropped node isn't evaluated and its epsilon isn't collected, but its own ledger lists every masked update it released. Under DP its noise was set for every planned round, so its ε is at most its target. `test_networked_study_carries_on_without_a_node_that_stops_answering` runs five real HTTP nodes and shuts one down at its gate verdict, at normalisation, in the second training round, at its epsilon or at its evaluation. Each time the study finishes with the other four. Where the model has an exact answer, it is the simulator's on the hospitals that trained: the other four when the node died at the gate, all five when it died at release.

The share-encryption keys are separate from the mask keys because the coordinator rebuilds a dropped node's mask key. If that key also opened the shares the node had sent, the coordinator could rebuild its seed too and unmask a late vector.

Nodes refuse:

- a reused context (reusing masks with different inputs would leak the difference);
- a threshold that isn't a majority (with a majority, no story about who dropped can collect both secrets of one node);
- a group, or a set of survivors, smaller than their policy's `min_secagg_k`, so a coordinator can't isolate one hospital in a small group or a small sum.

## Authentication: mutual TLS

`harmonifl pki init` makes a small certificate authority (CA) for the network (`harmonifl/pki.py`) and issues:

| File | What it is | Allowed use |
|---|---|---|
| `ca.pem` | The network CA's certificate; its private key is never written, so nobody can issue more | Signs the others |
| `hospital-<id>.pem`, `.key` | One per hospital node, valid for the names in `--hosts` (default `localhost`, `127.0.0.1`); no `.key` for a hospital that sent a [signing request](#each-hospitals-own-key) | TLS server only |
| `coordinator.pem`, `.key` | The coordinator; no `.key` if it sent a signing request | TLS client only |

A node started with `--tls-cert`, `--tls-key` and `--tls-ca` serves HTTPS and completes a connection only for a client certificate the CA signed for client use. Only the coordinator's certificate is one, so another hospital can't call a node, even with its own certificate. The coordinator, given `ca`, `cert` and `key` in `nodes.json`, accepts a node only if the node's certificate comes from the same CA and names the host it dialled. Both ends are authenticated and the traffic is encrypted, so someone on the network between them can't read or change what they send (model weights, evaluation summaries, counts, normalisation statistics) or pose as either end.

Every node certificate is valid for the same host names, so the CA and the host name don't say *which* hospital answered: on their own they would let any node's key pose as any hospital. Each node certificate names its hospital (common name `hospital-<id>`), so for an entry with `ca` the coordinator takes the node's hospital from the first certificate it shows (`coordinator.load_nodes`). It stops the study if the node reports another hospital in `/info`, if a later response comes with another hospital's certificate, if two entries in `nodes.json` answer as the same hospital, or if the node answers without a certificate. A copied or stolen node key can then pose only as its own hospital, and if that hospital is in the study too, the study stops.

`test_nodes_over_mutual_tls_answer_only_the_coordinator` starts three real `harmonifl node serve` processes with TLS. A study over HTTPS gives the simulator's model, and the nodes drop a caller with no certificate, with a certificate from another CA, or with a hospital's own certificate; a coordinator from another network refuses the node. The three TLS flags go together: giving only some of them is an error, never a silent plain-HTTP node. A bearer token still works on top of TLS (the demo uses both). Private keys are written unencrypted, readable only by their owner.

`test_coordinator_accepts_a_node_only_as_the_hospital_its_certificate_names` serves one hospital with another hospital's certificate. TLS accepts it; the coordinator refuses it before any node has released anything. The test also points a client at another hospital's node partway through, lists one hospital twice, and gives a plain-HTTP node an entry with `ca`: each stops the coordinator.

### Each hospital's own key

Plain `pki init` makes every key, so whoever runs it holds every hospital's private key. Instead, each hospital, and the coordinator, can make its own key and send only a certificate signing request:

```bash
harmonifl pki request --hospital 1 --out keys         # at hospital 1: keys/hospital-1.key never leaves
harmonifl pki request --coordinator --out keys        # at the coordinator
# collect only the .csr files in one folder, then whoever runs the CA:
harmonifl pki init --network runs/net/network --out runs/net/pki --requests requests
```

Both commands print the key's SHA-256 fingerprint. Before sending a certificate back, whoever ran `init` compares it with the sender over another channel (a phone call), so a request swapped on the way gets no certificate. `init` checks every request before it writes anything: a broken signature, a name other than its file's (`hospital-1.csr` must ask for `hospital-1`) or a key that isn't P-256 stops it. It takes only the key from a request. The use (server for a node, client for the coordinator) and the host names are the CA's choice, so a hospital can't ask for a client certificate, which would let it call other nodes, or for a CA of its own. Anyone without a request gets a key made by `init`, as before. The node then serves with its own key (`--tls-key keys/hospital-1.key --tls-cert runs/net/pki/hospital-1.pem`), and the coordinator's entries in `nodes.json` name its own `key`.

`test_each_hospital_can_keep_its_own_key_and_send_only_a_signing_request` makes a hospital's and the coordinator's keys with `pki request`, signs both requests, checks that neither key reached the CA's folder and that `init` shows the same fingerprints, then runs that hospital as a real `harmonifl node serve` process with its own key: the coordinator, with its own key, reaches it over mutual TLS as that hospital. `test_pki_signs_only_sound_requests_and_decides_what_each_certificate_may_do` files a request with another hospital's name, one with a broken signature and one with a P-384 key, each under the last hospital so that a check made while writing would leave the others' files behind: each stops `init` with nothing written. A request asking for a CA and a client certificate gets a server-only certificate that isn't a CA.

## Same answer as the simulator

`tests/test_network.py` runs the same network through the in-process simulator and through the HTTP nodes. Without DP the trained weights agree to 1e-6 and the best round is the same, so everything measured in the simulator carries over to the networked version.

Under DP only every hospital's epsilon matches. The simulator seeds each hospital's noise with the run's seed, so its numbers are reproducible. A node can't do that: on the network the coordinator chooses the seed and could regenerate the noise from it. So for every `train` request a node draws its Poisson sampling and its noise from the operating system's cryptographic generator instead of torch's ([docs/09](09-privacy.md#patient-level-differential-privacy-dppy-flpy)), and the networked model varies from run to run the way the simulator's varies from seed to seed (`test_node_draws_dp_sampling_and_noise_from_fresh_randomness`, `test_node_dp_randomness_comes_only_from_the_os`).

## Each hospital's own record

Every node writes its own ledger (default: next to its database, `*.ledger.jsonl`): its policy hash at start-up, every masked vector it released (with the context and group size), every reveal of shares (with the number of survivors and the hospitals it was told had dropped), every evaluation summary and count, its final epsilon, and every refusal. That is the hospital's audit trail, independent of the coordinator's.

## Containers

The `containers` job in `.github/workflows/ci.yml` builds the `Dockerfile` image, makes a small synthetic network and runs `docker-compose.yml`: four hospitals and a coordinator, each in its own container, as a non-root user, with each hospital's database mounted read-only. The job fails unless the coordinator exits with 0 and writes its output.

In the first run that passed (1 January 2027), all four hospitals passed the quality gate, trained for 10 rounds in flat mode with a target ε of 3, and were evaluated. This shows that the containers work, not how good the model is: the data are synthetic and small. All five containers ran on one CI machine over plain HTTP with bearer tokens. Separate machines, mutual TLS between containers and real data have not been tested in containers.

## Limits

- Mutual TLS has no revocation, and the CA's key isn't kept: replacing or adding a certificate means a new `pki init` and new certificates for everyone (issue #9). Hospitals can keep their own keys ([above](#each-hospitals-own-key)), but the demo script still lets `pki init` make them. `docker-compose.yml` still uses bearer tokens over plain HTTP.
- Every node must answer at start-up, when the coordinator asks each for its id and region. A node that stops answering later is left out for good ([above](#secure-aggregation-over-http)); it can't rejoin the same study.
- The coordinator is trusted to send the right group membership and every member's own public keys; nodes defend only against groups that are too small. Nodes never talk to each other, so a coordinator that swapped a node's peers' keys for its own, or listed members of its own making, could unmask that node's vector ([docs/22](22-how-it-works.md#5-secure-aggregation-the-sum-without-any-one-hospitals-vector)).
- The coordinator also chooses the DP config a node calibrates its noise from (the target ε, δ, a noise multiplier and the plan of rounds), and a node checks only the target ε against its policy and trains whenever asked. A coordinator that sent a noise multiplier of 0, a large δ or a short plan would get updates far less private than the node's policy allows, and the node's ledger gets its ε only when the coordinator asks for it ([docs/22](22-how-it-works.md#6-differential-privacy-a-bound-on-what-any-one-patient-can-change)).
- Evaluation summaries are per hospital (pooled AUROC would need individual predictions to leave). Their metrics are exact fractions of the hospital's test counts, so they can give back the counts a node withholds ([known gaps](13-known-gaps.md#privacy-doc)).
