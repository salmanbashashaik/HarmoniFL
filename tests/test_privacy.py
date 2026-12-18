import numpy as np
import pytest

from harmonifl import dp as dpmod
from harmonifl import fl
from harmonifl.audit import inversion, onerun
from harmonifl.ledger import Ledger
from harmonifl.secagg import ThinGroupError, decode, secure_sum


def test_secagg_sum_is_exact_and_masks_hide_inputs():
    rng = np.random.default_rng(0)
    xs = {f"h{i}": rng.normal(0, 100, 500) for i in range(5)}
    total, masked = secure_sum(xs, b"ctx", min_k=3, return_masked=True)
    np.testing.assert_allclose(total, sum(xs.values()), atol=1e-5)
    assert abs(np.corrcoef(decode(masked["h0"]), xs["h0"])[0, 1]) < 0.2
    with pytest.raises(ThinGroupError):
        secure_sum({"a": np.ones(3)}, b"ctx", min_k=2)


def test_hierarchy_with_one_regional_round_equals_flat(nodes, network, frames):
    flat = fl.run(nodes, fl.FLConfig(mode="flat", rounds=3))
    nodes2 = [fl.Node(i, frames[i.hospital_id]) for i in network]
    hier = fl.run(nodes2, fl.FLConfig(mode="hier", rounds=3, min_k=1, secagg="regional"))
    np.testing.assert_allclose(flat.weights, hier.weights, atol=1e-5)


def test_dp_hits_target_epsilon(nodes):
    res = fl.run(nodes, fl.FLConfig(mode="hier", rounds=3, min_k=1, lr=0.5, dp=dpmod.DPConfig(epsilon=2.0)))
    eps = np.array(list(res.epsilons.values()))
    assert np.all(eps <= 2.0 + 1e-3) and np.all(eps > 1.9)


def test_one_run_bound_and_no_noise_power(nodes):
    assert onerun.eps_lower_bound(50, 100) == 0.0
    assert onerun.eps_lower_bound(200, 200) == pytest.approx(4.19, abs=0.01)
    cfg = fl.FLConfig(mode="local", model="mlp", rounds=60, lr=1.0, select_best=False)
    loud = onerun.run(nodes, fl.FLConfig(**{**cfg.__dict__, "dp": dpmod.DPConfig(noise_multiplier=0.0)}))
    quiet = onerun.run(nodes, fl.FLConfig(**{**cfg.__dict__, "dp": dpmod.DPConfig(epsilon=1.0)}))
    assert loud["eps_lower_bound"] > quiet["eps_lower_bound"]
    assert not quiet["violation"]


def test_single_gradient_is_invertible_but_dp_gradient_is_not(nodes):
    cfg = fl.FLConfig(mode="flat", rounds=2)
    res = fl.run(nodes, cfg)
    out = inversion.probe(nodes, cfg, nodes[:2], res.weights)
    assert out["A_single_patient_gradient"] > 0.999
    assert out["D_single_patient_gradient_with_dp"] < 0.5


def test_ledger_chain_detects_tampering(tmp_path):
    led = Ledger(tmp_path / "l.jsonl")
    led.append("dp_count", node="h001", epsilon=0.1, query="q")
    led.append("model_release", artifact_id="m", epsilon_max=3.0, delta=1e-5, unit_of_privacy="patient",
               accountant="RDP", sigma_min=1.0, sigma_max=2.0, max_grad_norm=1.0, steps_max=10)
    assert led.verify() and "(3.00, 1e-05)-DP" in led.privacy_statement()
    lines = led.path.read_text().splitlines()
    led.path.write_text(lines[0].replace('"epsilon": 0.1', '"epsilon": 0.01') + "\n" + lines[1] + "\n")
    assert not led.verify()


def test_federated_recalibration_matches_pooled_fit_and_folds_into_model(nodes):
    from sklearn.linear_model import LogisticRegression
    res = fl.run(nodes, fl.FLConfig(mode="hier", rounds=3, min_k=1, secagg="regional", lr=1.0))
    a, c = fl.federated_recalibrate(nodes, res, slope=True)
    z = np.concatenate([fl._logits("logreg", res.weights, n.X["val"]) for n in nodes])
    y = np.concatenate([n.y["val"] for n in nodes])
    ref = LogisticRegression(C=1e9, tol=1e-10, max_iter=1000).fit(z.reshape(-1, 1), y)
    assert a == pytest.approx(ref.coef_[0, 0], rel=1e-3) and c == pytest.approx(ref.intercept_[0], abs=1e-3)
    folded = fl.fold_recalibration("logreg", res.weights, a, c)
    np.testing.assert_allclose(fl._logits("logreg", folded, nodes[0].X["val"]),
                               a * fl._logits("logreg", res.weights, nodes[0].X["val"]) + c, rtol=1e-4, atol=1e-4)


def test_intercept_only_recalibration_matches_observed_rate(nodes):
    res = fl.run(nodes, fl.FLConfig(mode="hier", rounds=3, min_k=1, secagg="regional", lr=1.0))
    a, c = fl.federated_recalibrate(nodes, res)
    assert a == 1.0
    w = fl.fold_recalibration("logreg", res.weights, a, c)
    p = np.concatenate([fl.predict("logreg", w, n.X["val"]) for n in nodes])
    y = np.concatenate([n.y["val"] for n in nodes])
    assert p.mean() == pytest.approx(y.mean(), abs=1e-4)  # calibration-in-the-large on validation


def test_site_intercepts_shrink_each_hospitals_calibration_gap(nodes):
    res = fl.run(nodes, fl.FLConfig(mode="hier", rounds=3, min_k=1, secagg="regional", lr=0.3))
    personal = fl.local_intercepts(nodes, res)
    for n in nodes:
        y = n.y["val"]
        gap_global = abs(fl.predict("logreg", res.weights, n.X["val"]).mean() - y.mean())
        gap_site = abs(fl.predict("logreg", personal[n.id], n.X["val"]).mean() - y.mean())
        assert gap_site <= gap_global + 1e-9
        assert np.allclose(personal[n.id][:-1], res.weights[:-1])  # only the intercept moves


def test_dp_arms_tune_on_proxy_and_train_once(network, frames):
    from harmonifl import experiments as ex
    cfg = fl.FLConfig(mode="hier", rounds=2, min_k=1, secagg="regional", dp=dpmod.DPConfig(epsilon=3.0))
    proxy = (network, frames)  # stands in for the public synthetic proxy network
    res, nodes, private_runs, tuned_on = ex._tuned(network, frames, cfg, 0, True, proxy=proxy)
    assert private_runs == 1 and "proxy" in tuned_on and res.cfg.lr in ex.DP_LR_GRID
    res2, _, k2, where = ex._tuned(network, frames, fl.FLConfig(mode="hier", rounds=2, min_k=1), 0, True, proxy=proxy)
    assert k2 == len(ex.LR_GRID) and where == "validation data"


def test_calibration_in_the_large():
    import numpy as np
    from harmonifl.metrics import calibration_in_the_large
    y = np.array([1] * 20 + [0] * 80)
    p = np.full(100, 0.1)
    expected = np.log(0.2 / 0.8) - np.log(0.1 / 0.9)
    assert abs(calibration_in_the_large(y, p) - expected) < 1e-6
    assert abs(calibration_in_the_large(y, np.full(100, 0.2))) < 1e-6
