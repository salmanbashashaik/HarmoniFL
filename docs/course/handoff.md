# Three-laptop rehearsal for sequential training

Can a second synthetic hospital improve a model on a hospital that neither trainer has seen? The three commands work offline. Each creates only its own synthetic site, checks the local quality gate, filters by study consent and applies its role's permissions. The third role has no training or weight export permission.

**Use only the demo files created by these commands.** The packets contain unprotected model weights. The first packet also has synthetic training means and scales. There is no differential privacy, secure aggregation or authentication of a sender in this exercise. Never substitute patient records, actual hospital weights or production credentials.

## Before starting

Use the same revision on all machines. In a fresh Python 3.12 environment, from the repository root, run these commands and record the revision. CPU is the default. For compatible NVIDIA hardware, install CUDA-enabled PyTorch and add `--device cuda` to either training command. The scoring role uses CPU.

```sh
git rev-parse HEAD
python -m pip install -e .
```

Use fresh output directories for each attempt. Save each printed receipt and keep `local.jsonl` on the originating laptop. Share each file as bytes. Confirm its printed SHA-256 value separately with its sender. A digest checks the file received, but cannot identify the computer or prove who ran the command.

## A · First trainer (suggested operator Salman)

```sh
python -m harmonifl.handoff start --out runs/site-a
```

Send `runs/site-a/first.json` and its digest to **both** other operators. This packet contains the original three-epoch weights, a six-epoch control trained only at A, and the scaler fitted only on A's training split. The six epochs in the receipt include both the shared prefix and the three extra control epochs.

## B · Second trainer (suggested operator Krish)

Place `first.json` in the repository's ignored `runs` directory, creating it if needed. Replace `FIRST_SHA` with A's 64-character digest.

```sh
python -m harmonifl.handoff continue --first runs/first.json --first-sha FIRST_SHA --out runs/site-b
```

B starts from the three-epoch checkpoint and trains for three additional local epochs using the same scaling. Send `runs/site-b/second.json` and its digest to C. B's packet records the digest of the exact first file it consumed. No optimizer state is needed because the study uses SGD without momentum.

## C · Held-out evaluator (suggested operator Hrutil)

Put both received files under `runs`. Replace both digest placeholders with the values from A and B. Never select a checkpoint or tune a threshold based on these scores.

```sh
python -m harmonifl.handoff evaluate --first runs/first.json --first-sha FIRST_SHA --second runs/second.json --second-sha SECOND_SHA --out runs/site-c
```

C checks the parent digest, run identifier, packet types, feature order, dimensions and numeric values before creating its site. All three models score the same consenting synthetic patients. The evaluator does not refit the scaler. The receipt must show zero fits. The aggregate output is `runs/site-c/scores.json`. A single-class target can have unavailable metrics.

## Evidence to keep

The table records the team’s offline rehearsal. The dates and laptops come from operator reports. Keep machine names, hardware serial numbers and personal paths out of Git.

| Evidence | A | B | C |
|---|---|---|---|
| Reported laptop and date | Salman's MacBook, 27 December 2026 | Krish's laptop, 29 December 2026 | Hrutil's laptop, 31 December 2026 |
| Git revision, printed run ID, device | `263458f`, `dcb57dc6b11f4b7aa7de52c38c7cda04`, CPU | same revision and run ID, CUDA | same revision and run ID, CPU |
| Expected local fits | 6 | 3 | 0 |
| File and digest to check | first.json `3c9d3b9185c6dc0d798274d20ae93d757db6ac82fdb83c24e7c8b70158ff52fd` | second.json `d923c5f716712fabf564c9d0e89f8ef9a4f3d78dfb9902d2d2999e685926eb46` | scores.json `45d58a314409a7f186922f577ff824199c38692f1cb133c37202f1186fa87ff6` |

B's laptop, revision and three fits are as Krish reported them. The received `second.json` was checked on 29 December: its digest matches the one he sent, and it names A's digest and run ID.

Verify that all three receipts have the same run ID. In `scores.json`, compare `first_sha` and `second_sha` with the original senders' digests. Record each operator's confirmation separately. If anything differs, stop and check that the files came from the same run. Use a new directory to retry. Mere possession of a packet or a passing local test does not establish three-machine execution.

## Evaluation on 31 December 2026

Hrutil’s terminal receipt records `evaluate`, `cpu` and `fits = 0` on the same run as A and B. The [evaluator at the recorded revision](https://github.com/salmanbashashaik/HarmoniFL/blob/263458fed474a9c3dd927c334b0813555ff64807/harmonifl/handoff.py) checks both packet digests and requires B to name A as its parent. It scored all three checkpoints on synthetic site 5. See the [results and interpretation](report.md#three-laptop-handoff).

**Receipt check.** We rebuilt the expected output in memory from the full-precision scores in the receipt, the run ID, the two input digests and the evaluator’s fixed fields (`source="synthetic"`, `held_out=5`, `training_updates=0`). Sorting JSON keys, appending one newline and encoding as UTF-8 reproduced the SHA-256 above. This checks consistency with the receipt. The original output file was unavailable for independent hashing. The digest alone cannot identify a laptop.

To check a retained copy of the original file without altering it, run this from the repository root on the evaluation laptop.

```sh
python -c "import hashlib, pathlib; print(hashlib.sha256(pathlib.Path('runs/site-c/scores.json').read_bytes()).hexdigest())"
```

Compare the printed value with column C. Keep the original file and local ledger outside Git.

## Local smoke test on 27 December 2026

Three independent CPU processes ran on **one computer**. The sites used distinct synthetic seeds 701, 702 and 703, with separate patient identifiers. The model was logistic regression on the first 24 ICU hours. Learning rate was 0.05 and batch size was 32. The reference and continued models each trained for six total epochs, with potentially different numbers of minibatches. The three-epoch control shows what changed after the handoff.

| Frozen model | AUROC ↑ | Brier score ↓ |
|---|---:|---:|
| A for three epochs | 0.8421 | 0.1905 |
| A for six epochs | 0.7824 | 0.1453 |
| A for three, then B for three | 0.8160 | 0.0747 |

The continued model had the lowest squared probability error and ranked patients better than the six-epoch control. The three-epoch checkpoint ranked patients best. This one fixture cannot establish a general improvement. Testing on additional independent networks, with matched optimization budgets and reversed orders, is a separate research step. The trial does not establish clinical validity.

## Step C on A's and B's real files, 31 December 2026

Claude ran this step for Salman while Hrutil was away. It used A's original `first.json` from Salman's MacBook and B's `second.json` from Krish's laptop, on a Linux cloud machine: a separate user account that couldn't open the other roles' folders, with its own clone at `263458f`. Both digests matched the senders', and the run made no training updates.

| Frozen model | AUROC ↑ | Brier score ↓ |
|---|---:|---:|
| A for three epochs | 0.8421 | 0.1905 |
| A for six epochs | 0.7824 | 0.1453 |
| A for three, then B for three | 0.8160 | 0.0747 |

The cloud output had SHA-256 `2332fc242de1614e5903ba56ad5fda96384cb72edb53f75c3b111b8eea7ce09f`. The laptop run in [column C](#evidence-to-keep) produced a different digest. The six published scores agree to four decimal places. Rounded values cannot establish byte equality or explain the difference. Check each file against its own receipt. Both evaluations reused the same synthetic test site and checkpoints, so they do not provide independent evidence about performance.

## Isolated three-account run on 29 December 2026

All three roles ran on **one Linux cloud machine**, started by one operator (Claude, for Salman). This was a stand-in, run before B's file arrived. It is not Krish's or Hrutil's step, and it doesn't fill the table above. It also doesn't use A's file from the table: that file is on Salman's MacBook, which was offline.

Each role had its own user account, its own clone from GitHub at `263458f` and its own Python 3.12 environment. A couldn't open B's or C's home folder, and C couldn't open A's or B's. Only the packets were copied across: `first.json` to B and C, `second.json` to C.

| | A | B | C |
|---|---|---|---|
| Local fits | 6 | 3 | 0 |
| Output | first.json | second.json | scores.json |
| SHA-256 | `31529f8815ca6df2d4c0f4fbb84ab8b6442f9e58d9ea0bf379588778cff1cac2` | `2781f7296ecb89d49379dd7eb7cf4cd1df99cd1313001e2b215f10902c456503` | `4980272ef7f4e041d87502827684a76b81d10963d269675f82d67b8ff890c634` |

All three receipts have run ID `7058c23dbc76485caa8d4df4608a9dfc`, and `scores.json` names both senders' digests. C refused `second.json` when given a wrong digest, then scored it with the right one. The scores equal the smoke test's to four decimals, as expected: the seeds are fixed, so this checks the handoff and adds no evidence about the model.

A packet can't be recreated on another computer. Rerunning A's step on Linux with the MacBook's run ID gave a different digest, so B and C need the original `first.json`.

Run `python -m pytest -q tests/test_handoff.py` with the development dependencies installed to check the continuation against an independent replay and exercise the refusal paths.
