import math
import random
import secrets
from collections import Counter

import duckdb
import pytest
from fastapi.testclient import TestClient
from scipy.stats import chisquare

from harmonifl import analytics, policy, query
from harmonifl.cohort import CohortSpec, cohort_sql
from harmonifl.experiments import _policy_filter
from harmonifl.fl import FLConfig
from harmonifl.dp import DPConfig
from harmonifl.ledger import Ledger
from harmonifl.node_service import HospitalNode, create_app
from harmonifl.policy import CountBudget, Policy, PolicyRefusal


def test_policy_roundtrip_validation_and_hash(tmp_path):
    p = Policy(hospital_id="7", min_cell=20, max_training_epsilon=3.0, allowed_outputs=("dq_summary", "counts"))
    p.save(tmp_path / "7.json")
    q = Policy.load(tmp_path / "7.json")
    assert q == p and q.digest == p.digest and len(p.digest) == 64
    assert Policy(hospital_id="7").digest != p.digest
    with pytest.raises(ValueError, match="unknown policy fields"):
        Policy.from_dict({"hospital_id": "1", "min_cel": 5})
    with pytest.raises(ValueError, match="min_cell"):
        Policy(min_cell=0)
    with pytest.raises(ValueError, match="allowed_outputs"):
        Policy(allowed_outputs=("rows",))


def test_training_refusals_are_explicit():
    strict = Policy(hospital_id="1", require_dp_training=True, max_training_epsilon=3.0, min_secagg_k=4)
    with pytest.raises(PolicyRefusal, match="require_dp_training"):
        strict.check_training(None, 5)
    with pytest.raises(PolicyRefusal, match="max_training_epsilon"):
        strict.check_training(8.0, 5)
    with pytest.raises(PolicyRefusal, match="min_secagg_k"):
        strict.check_training(3.0, 3)
    strict.check_training(3.0, 4)
    with pytest.raises(PolicyRefusal, match="participate"):
        Policy(hospital_id="2", participate=False).check_training(3.0, 10)


def test_count_budget_runs_out_and_survives_restarts(tmp_path):
    pol = Policy(hospital_id="1", count_epsilon_budget=0.25)
    b = CountBudget(pol)
    b.spend(0.1)
    b.spend(0.1)
    with pytest.raises(PolicyRefusal, match="count_epsilon_budget"):
        b.spend(0.1)
    ledger = Ledger(tmp_path / "l.jsonl")
    ledger.append("dp_count", node="1", epsilon=0.2)
    ledger.append("dp_count", node="2", epsilon=5.0)
    assert abs(CountBudget.from_ledger(pol, ledger, "1").spent - 0.2) < 1e-12


def test_network_settings_take_the_strictest():
    s = policy.network_settings([Policy(min_cell=11, min_secagg_k=3), Policy(min_cell=20, min_secagg_k=5),
                                 Policy(participate=False, min_cell=100)])
    assert s["min_cell"] == 20 and s["min_k"] == 5


def test_policy_filter_drops_refusers_and_tightens_min_k(network):
    ids = [str(i.hospital_id) for i in network]
    pols = {h: Policy(hospital_id=h) for h in ids}
    pols[ids[0]] = Policy(hospital_id=ids[0], max_training_epsilon=3.0)
    cfg = FLConfig(mode="flat", dp=DPConfig(8.0))
    kept, cfg2, refusals = _policy_filter(network, cfg, pols)
    assert [str(i.hospital_id) for i in kept] == ids[1:]
    assert refusals == [{"hospital": ids[0], "rule": "max_training_epsilon", "reason": "epsilon 8 > allowed 3"}]
    kept, _, refusals = _policy_filter(network, FLConfig(mode="flat", dp=DPConfig(3.0)), pols)
    assert len(kept) == len(ids) and not refusals
    pols[ids[1]] = Policy(hospital_id=ids[1], min_secagg_k=len(ids))
    _, cfg3, _ = _policy_filter(network, FLConfig(mode="flat"), pols)
    assert cfg3.min_k == len(ids)
    kept, _, _ = _policy_filter(network, FLConfig(mode="local"), {h: Policy(hospital_id=h, participate=False)
                                                                  for h in ids})
    assert len(kept) == len(ids)  # local-only releases nothing, so it is not checked


def test_feasibility_obeys_each_hospitals_policy(network, tmp_path):
    dbs = {str(i.hospital_id): i.db_path for i in network}
    pols = {h: Policy(hospital_id=h) for h in dbs}
    first = next(iter(dbs))
    pols[first] = Policy(hospital_id=first, count_epsilon_budget=0.05)
    ledger = Ledger(tmp_path / "l.jsonl")
    out = analytics.feasibility(dbs, CohortSpec(), epsilon=0.1, ledger=ledger, policies=pols)
    assert first not in out["per_node"] and out["refusals"][0]["rule"] == "count_epsilon_budget"
    kinds = [e["kind"] for e in ledger.entries()]
    assert kinds.count("refusal") == 1 and kinds.count("dp_count") == len(dbs) - 1
    assert "refused" in ledger.privacy_statement() and ledger.verify()


def test_query_widens_age_bands_to_policy_and_suppresses_small_cells(network, tmp_path):
    info = network[0]
    con = duckdb.connect(info.db_path, read_only=True)
    pol = Policy(hospital_id="a", min_age_band_years=20, min_cell=11)
    q = query.CountQuery(group_by=("age_band", "sex"), age_band_years=5, epsilon=1.0)
    ans = query.answer(con, q, pol, CountBudget(pol), random.Random(0))
    assert ans["age_band_years"] == 20 and "widened" in ans["level_reason"]
    assert all(c["count"] >= 11 for c in ans["cells"])
    assert all(int(c["age_band"].split("-")[1]) - int(c["age_band"].split("-")[0]) == 19 for c in ans["cells"])
    true_total = con.execute("SELECT count(*) FROM person").fetchone()[0]
    assert sum(c["count"] for c in ans["cells"]) <= true_total + 50
    con.close()

    dbs = {str(i.hospital_id): i.db_path for i in network}
    pols = {h: Policy(hospital_id=h, min_age_band_years=10) for h in dbs}
    pols[next(iter(dbs))] = Policy(hospital_id=next(iter(dbs)), allowed_outputs=("dq_summary",))
    budgets = {h: CountBudget(p) for h, p in pols.items()}
    out = query.federated_counts(dbs, query.CountQuery(group_by=("sex",), epsilon=0.5), pols, budgets,
                                 Ledger(tmp_path / "q.jsonl"))
    assert len(out["refusals"]) == 1 and out["refusals"][0]["rule"] == "allowed_outputs"
    assert {c["sex"] for c in out["combined_by_age_band_width"]["no_age_band"]} <= {"male", "female_or_unknown"}


def test_query_noise_is_fresh_for_every_answer(network, tmp_path):
    dbs = {str(i.hospital_id): i.db_path for i in network}
    pols = {h: Policy(hospital_id=h, min_cell=1) for h in dbs}
    q = query.CountQuery(group_by=("age_band", "sex"), epsilon=0.1)
    released = [query.federated_counts(dbs, q, pols, {h: CountBudget(p) for h, p in pols.items()},
                                       Ledger(tmp_path / f"q{k}.jsonl"))["per_hospital"] for k in range(2)]
    seed0, rng = {}, random.Random(0)  # what seed 0 would release: one stream over the sorted hospitals
    for h in sorted(dbs):
        con = duckdb.connect(dbs[h], read_only=True)
        seed0[h] = query.answer(con, q, pols[h], CountBudget(pols[h]), rng)
        con.close()
    assert released[0] != released[1] and seed0 not in released


def test_feasibility_noise_is_fresh_for_every_answer(network, tmp_path):
    dbs = {str(i.hospital_id): i.db_path for i in network}
    released = [analytics.feasibility(dbs, CohortSpec(), epsilon=0.1, ledger=Ledger(tmp_path / f"f{k}.jsonl"))
                ["per_node"] for k in range(2)]
    seed0, rng = {}, random.Random(0)  # what seed 0 would release: one stream over the hospitals in order
    for h, db in dbs.items():
        con = duckdb.connect(db, read_only=True)
        true = con.execute(f"SELECT count(DISTINCT person_id) FROM ({cohort_sql(CohortSpec())})").fetchone()[0]
        con.close()
        seed0[h] = analytics.dp_count(true, 0.1, rng)
    assert released[0] != released[1] and seed0 not in released


@pytest.mark.parametrize("epsilon", [0.1, 0.5, 3.0])
def test_discrete_laplace_draws_exactly_its_distribution(epsilon):
    """P(y) = (1 - q) / (1 + q) * q^|y| with q = exp(-epsilon), which makes a count of sensitivity 1 epsilon-DP.
    0.5 and 3 are small exact ratios; the float 0.1 is 3602879701896397 / 2^55. Every draw is an int."""
    n, q, rng = 50_000, math.exp(-epsilon), random.Random(1)
    draws = Counter(analytics.discrete_laplace(epsilon, rng) for _ in range(n))
    assert all(type(y) is int for y in draws)
    k = math.floor(math.log(5 * (1 + q) / ((1 - q) * n)) / math.log(q))  # every bin expects at least 5 draws
    observed = ([sum(c for y, c in draws.items() if y <= -k)] + [draws[y] for y in range(1 - k, k)]
                + [sum(c for y, c in draws.items() if y >= k)])
    tail = n * q ** k / (1 + q)
    expected = [tail] + [n * (1 - q) / (1 + q) * q ** abs(y) for y in range(1 - k, k)] + [tail]
    assert chisquare(observed, expected).pvalue > 0.01


def test_every_count_release_adds_discrete_laplace_noise_from_the_os(network, tmp_path, monkeypatch):
    """Feasibility counts, `harmonifl query` and a node's `/count` add `discrete_laplace` noise drawn from
    `secrets.SystemRandom`, the operating system's cryptographic generator: with that swapped for a seeded one,
    every release equals a rebuild from the same seed, so no other noise (numpy's floating-point Laplace) is added."""
    monkeypatch.setattr(secrets, "SystemRandom", lambda: random.Random(7))
    dbs = {str(i.hospital_id): i.db_path for i in network}
    pols = {h: Policy(hospital_id=h, min_cell=1) for h in dbs}
    q = query.CountQuery(group_by=("age_band", "sex"), epsilon=0.1)
    ledger = Ledger(tmp_path / "l.jsonl")
    feasible = analytics.feasibility(dbs, CohortSpec(), epsilon=0.1, ledger=ledger)["per_node"]
    counts = query.federated_counts(dbs, q, pols, {h: CountBudget(p) for h, p in pols.items()}, ledger)
    h0 = str(network[0].hospital_id)
    node = TestClient(create_app(HospitalNode(network[0], pols[h0], tmp_path / "h.ledger.jsonl")))
    assert node.post("/v1/count", json={"query": q.to_dict()}).json() == counts["per_hospital"][h0]
    for h, db in dbs.items():
        con = duckdb.connect(db, read_only=True)
        true = con.execute(f"SELECT count(DISTINCT person_id) FROM ({cohort_sql(CohortSpec())})").fetchone()[0]
        assert feasible[h] == analytics.dp_count(true, 0.1, random.Random(7))
        assert counts["per_hospital"][h] == query.answer(con, q, pols[h], CountBudget(pols[h]), random.Random(7))
        con.close()
    assert {e["mechanism"] for e in ledger.entries() if e["kind"] == "dp_count"} == {"discrete Laplace"}
