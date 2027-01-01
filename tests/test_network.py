import json
import os
import pathlib
import random
import re
import secrets
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time

import duckdb
import httpx
import numpy as np
import pytest
import torch
import uvicorn
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from fastapi.testclient import TestClient

from harmonifl import cli, coordinator, fl, pki, query
from harmonifl.dp import DPConfig
from harmonifl.ledger import Ledger
from harmonifl.node_service import HospitalNode, cfg_to_dict, create_app
from harmonifl.policy import CountBudget, Policy


def _clients(network, tmp_path, policies=None, token=None):
    out = []
    for i in network:
        node = HospitalNode(i, (policies or {}).get(i.hospital_id), tmp_path / f"h{i.hospital_id}.ledger.jsonl")
        out.append(coordinator.NodeClient(TestClient(create_app(node, token=token)), token))
    return out


@pytest.fixture
def serve():
    """Runs a node app as a real HTTP server on localhost; returns its URL and a function that kills it."""
    servers = []

    def stop(server, thread):
        server.should_exit = True
        thread.join()

    def start(app):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        while not server.started:
            time.sleep(0.01)
        servers.append((server, thread))
        return f"http://127.0.0.1:{sock.getsockname()[1]}", lambda: stop(server, thread)

    yield start
    for server, thread in servers:
        stop(server, thread)


class _KilledAfterShares(coordinator.NodeClient):
    """Its node's server is shut down after the share round, before it can send its masked vector."""

    def __init__(self, http, kill):
        super().__init__(http)
        self.kill = kill

    def post(self, path, body=None):
        if path.endswith("/contribute"):
            self.kill()
        return super().post(path, body)


@pytest.mark.parametrize("min_secagg_k", [3, 5])
def test_secure_sum_over_http_survives_a_node_killed_mid_round(network, tmp_path, serve, min_secagg_k):
    nodes = [HospitalNode(i, Policy(hospital_id=str(i.hospital_id), min_secagg_k=min_secagg_k),
                          tmp_path / f"h{i.hospital_id}.ledger.jsonl") for i in network]
    victim, clients = nodes[2].id, {}
    for n in nodes:
        url, kill = serve(create_app(n))
        http = httpx.Client(base_url=url)
        clients[n.id] = _KilledAfterShares(http, kill) if n.id == victim else coordinator.NodeClient(http)
    survivors = [n for n in nodes if n.id != victim]
    if min_secagg_k > len(survivors):  # every hospital requires all 5: none will unmask a sum of 4
        with pytest.raises(coordinator.NodeRefused, match="min_secagg_k"):
            coordinator.secure_sum(clients, "norm_stats", "norm|all")
        return
    total = coordinator.secure_sum(clients, "norm_stats", "norm|all")
    np.testing.assert_allclose(total, sum(n.node.stats_contribution() for n in survivors), atol=1e-6)
    released = [e for n in nodes for e in n.ledger.entries() if e["kind"] == "release"]
    assert sum(e["what"] == "masked norm_stats vector" for e in released) == len(survivors)
    assert [e["dropped"] for e in released if e["what"] == "secure-aggregation shares"] == [[victim]] * len(survivors)


class _KilledAt(coordinator.NodeClient):
    """Its node's server is shut down just before the coordinator's `nth` call that `hits`."""

    def __init__(self, http, kill, hits, nth):
        super().__init__(http)
        self.kill, self.hits, self.left = kill, hits, nth

    def _call(self, method, path, body=None):
        if self.hits(path, body):
            self.left -= 1
            if self.left == 0:
                self.kill()
        return super()._call(method, path, body)


@pytest.mark.parametrize("hits, nth, trained_on", [
    (lambda p, b: p == "/dq", 1, "others"),
    (lambda p, b: p == "/normalize", 1, None),
    (lambda p, b: p.endswith("/contribute") and b["op"] == "train", 2, None),
    (lambda p, b: p == "/train/epsilon", 1, "all"),
    (lambda p, b: p == "/evaluate", 1, "all")],
    ids=["gate verdict", "normalisation", "training round 2", "epsilon", "evaluation"])
def test_networked_study_carries_on_without_a_node_that_stops_answering(network, frames, tmp_path, serve,
                                                                         hits, nth, trained_on):
    """A node shut down at any step after start-up is left out of the rest of the study, which finishes with
    the other four. Where the model has an exact answer, it is the simulator's on the hospitals that trained."""
    cfg = fl.FLConfig(mode="flat", rounds=2, secagg="all", lr=0.3)
    nodes = [HospitalNode(i, None, tmp_path / f"h{i.hospital_id}.ledger.jsonl") for i in network]
    victim, clients = nodes[2].id, {}
    for n in nodes:
        url, kill = serve(create_app(n))
        http = httpx.Client(base_url=url)
        clients[n.id] = _KilledAt(http, kill, hits, nth) if n.id == victim else coordinator.NodeClient(http)
    ledger = Ledger(tmp_path / "coord.jsonl")
    net = coordinator.run(clients, cfg, ledger, log=lambda *_: None)
    assert net.dropped == [victim] and len(net.history) == cfg.rounds
    assert sorted(net.evaluation) == sorted(set(clients) - {victim})
    assert victim not in net.gate or net.gate[victim]["passed"]  # never reported as failing the gate
    assert f"left out of the rest of the study: {victim}" in coordinator.report(net)
    assert [e["dropped"] for e in ledger.entries() if e["kind"] == "model_release"] == [[victim]]
    if trained_on is not None:
        kept = [i for i in network if trained_on == "all" or f"h{i.hospital_id:03d}" != victim]
        sim = fl.run([fl.Node(i, frames[i.hospital_id]) for i in kept], cfg)
        assert net.best_round == sim.best_round
        np.testing.assert_allclose(net.weights, sim.weights, atol=1e-6)


@pytest.mark.parametrize("dp", [None, DPConfig(3.0)])
def test_networked_federation_equals_in_process_simulator(network, frames, tmp_path, dp):
    """Without DP the nodes give the simulator's model; under DP their noise is their own, so only epsilon matches."""
    cfg = fl.FLConfig(mode="hier", rounds=3, region_rounds=2, secagg="regional", min_k=3, dp=dp, lr=0.3)
    sim = fl.run([fl.Node(i, frames[i.hospital_id]) for i in network], cfg)
    ledger = Ledger(tmp_path / "coord.jsonl")
    clients = _clients(network, tmp_path)
    if dp is None:
        # A previous DP charge must not label the current nonprivate model as private.
        first = network[0].hospital_id
        Ledger(tmp_path / f"h{first}.ledger.jsonl").append(
            "dp_training", node=clients[0].get("/info")["node_id"], sigma=4.0, q=1.0, steps=1,
            epsilon=1.0, delta=1e-5)
        assert clients[0].get("/train/epsilon")["epsilon"] > 0
    net = coordinator.run(clients, cfg, ledger, log=lambda *_: None)
    np.testing.assert_allclose(net.norm[0], sim.norm[0], rtol=1e-6)
    if dp is None:
        assert net.epsilons == {}
        assert net.best_round == sim.best_round
        np.testing.assert_allclose(net.weights, sim.weights, atol=1e-6)
    else:  # the seed the coordinator chose no longer gives the nodes' noise
        assert np.abs(net.weights - sim.weights).max() > 1e-6
        assert set(net.epsilons) == set(sim.epsilons)
        for k in sim.epsilons:
            assert abs(net.epsilons[k] - sim.epsilons[k]) < 1e-9
    assert all(g["passed"] for g in net.gate.values())
    assert sum(net.bytes_per_node.values()) > 0 and ledger.verify()
    assert "Networked federation run" in coordinator.report(net)


@pytest.mark.parametrize("dp, batch_size", [
    (DPConfig(noise_multiplier=0.0), 32),  # node must override the zero multiplier
    (DPConfig(3.0), 10 ** 6),                     # one batch of every patient: only the noise is random
    (DPConfig(noise_multiplier=0.0), 10 ** 6)])  # even full-batch training must add noise
def test_node_draws_dp_sampling_and_noise_from_fresh_randomness(network, tmp_path, dp, batch_size):
    """Under DP a node seeds neither its Poisson sampling nor its noise from the run's seed, which the coordinator
    chose and could regenerate them from: the same training request twice gives different updates."""
    clients = {c.get("/info")["node_id"]: c for c in _clients(network[:3], tmp_path)}
    f = len(fl.FEATURES)
    for c in clients.values():  # any normalisation will do: the two requests are compared with each other
        c.post("/normalize", {"mean": [0.0] * f, "std": [1.0] * f})
        c.post("/train/setup", {"cfg": cfg_to_dict(fl.FLConfig(mode="flat", dp=dp, batch_size=batch_size))})
    args = {"weights": [0.0] * (f + 1), "round": 0, "tau": 0}
    first, second = (coordinator.secure_sum(clients, "train", "r0|t0|national", args) for _ in range(2))
    assert np.abs(first - second).max() > 1e-6


def test_node_dp_randomness_comes_only_from_the_os(network, tmp_path, monkeypatch):
    """A node's Poisson sampling and noise come only from the operating system's cryptographic generator
    (`secrets.token_bytes`), never from torch's generator, a Mersenne Twister, or a seed: torch's samplers aren't
    called, and with that stream fixed the same request gives the same update however torch's generator was set,
    and another stream a different one."""
    clients = {c.get("/info")["node_id"]: c for c in _clients(network[:3], tmp_path)}
    f = len(fl.FEATURES)
    for c in clients.values():
        c.post("/normalize", {"mean": [0.0] * f, "std": [1.0] * f})
        c.post("/train/setup", {"cfg": cfg_to_dict(fl.FLConfig(mode="flat", dp=DPConfig(3.0)))})
    stream = []
    monkeypatch.setattr(secrets, "token_bytes", lambda n: stream[0].bytes(n))
    for sampler in ("rand", "normal"):  # what Opacus' Poisson sampling and noise call
        monkeypatch.setattr(torch, sampler, lambda *a, **k: pytest.fail("torch's generator was used"))
    args = {"weights": [0.0] * (f + 1), "round": 0, "tau": 0}

    def train(stream_seed, torch_seed):
        stream[:] = [np.random.default_rng(stream_seed)]
        torch.manual_seed(torch_seed)
        return coordinator.secure_sum(clients, "train", "r0|t0|national", args)

    first = train(1, 0)
    np.testing.assert_array_equal(train(1, 1), first)
    assert np.abs(train(2, 0) - first).max() > 1e-6


def test_nodes_refuse_reused_contexts_small_groups_and_bad_tokens(network, tmp_path):
    clients = _clients(network[:2], tmp_path, token="s3cret")
    a, b = clients
    a.meta, b.meta = a.get("/info"), b.get("/info")
    keys = {c.meta["node_id"]: c.post("/secagg/ctx1/key") for c in clients}
    with pytest.raises(coordinator.NodeRefused, match="majority"):  # 1 of 2 shares would open a secret
        a.post("/secagg/ctx1/shares", {"keys": keys, "t": 1})
    a.post("/secagg/ctx1/shares", {"keys": keys, "t": 2})
    sealed = b.post("/secagg/ctx1/shares", {"keys": keys, "t": 2})["shares"]
    with pytest.raises(coordinator.NodeRefused, match="min_secagg_k"):  # default policy: groups of >= 3
        a.post("/secagg/ctx1/contribute", {"op": "norm_stats", "shares": {b.meta["node_id"]: sealed[a.meta["node_id"]]}})
    with pytest.raises(coordinator.NodeRefused, match="already used"):
        a.post("/secagg/ctx1/key")
    bad = coordinator.NodeClient(a.http, token="wrong")
    with pytest.raises(Exception, match="401"):
        bad.get("/info")


def test_node_policy_refuses_training_above_its_epsilon(network, tmp_path):
    strict = {network[0].hospital_id: Policy(hospital_id=str(network[0].hospital_id), max_training_epsilon=1.0)}
    cfg = fl.FLConfig(mode="flat", rounds=1, secagg="regional", min_k=3, dp=DPConfig(3.0))
    with pytest.raises(coordinator.NodeRefused, match="max_training_epsilon"):
        coordinator.run(_clients(network, tmp_path, strict), cfg, log=lambda *_: None)
    entries = Ledger(tmp_path / f"h{network[0].hospital_id}.ledger.jsonl").entries()
    assert any(e["kind"] == "refusal" and e["rule"] == "max_training_epsilon" for e in entries)


def test_node_count_draws_fresh_noise_whatever_seed_is_sent(network, tmp_path):
    info = network[0]
    pol = Policy(hospital_id=str(info.hospital_id), min_cell=1)
    http = TestClient(create_app(HospitalNode(info, pol, tmp_path / "h.ledger.jsonl")))
    body = {"query": {"group_by": ["age_band", "sex"], "epsilon": 0.1}, "seed": 0}
    first, second = (http.post("/v1/count", json=body).json()["cells"] for _ in range(2))
    con = duckdb.connect(info.db_path, read_only=True)
    q = query.CountQuery(group_by=("age_band", "sex"), epsilon=0.1)
    seed0 = query.answer(con, q, pol, CountBudget(pol), random.Random(0))["cells"]  # what seed 0 would answer
    con.close()
    assert first != second and seed0 not in (first, second)


def test_node_evaluation_summary_withholds_small_counts(network, tmp_path):
    """A node's evaluation summary gives its test split's size and death rate, which together give its numbers of
    test deaths and survivors, only if those are each 0 or at least its policy's `min_cell`."""
    info = network[0]
    node = HospitalNode(info, None, tmp_path / "h.ledger.jsonl")
    http = TestClient(create_app(node))
    f = len(fl.FEATURES)
    http.post("/v1/normalize", json={"mean": [0.0] * f, "std": [1.0] * f})
    w = np.random.default_rng(0).normal(0, 0.3, f + 1).tolist()
    y = node.node.y["test"]
    n, deaths = len(y), int(y.sum())
    assert 0 < deaths < 11 < n - deaths  # 1 to 3 test deaths per hospital on this network
    for labels, min_cell, released in [
            (y, 11, False),              # the default policy
            (y, deaths + 1, False),      # one death short of min_cell
            (y, deaths, True),           # deaths and survivors both at least min_cell
            (1 - y, deaths + 1, False),  # many deaths, but one survivor short
            (1 - y, deaths, True),
            (0 * y, n, True),            # no deaths: a count of 0 may be released
            (0 * y, n + 1, False)]:      # but not too few survivors
        node.policy = Policy(hospital_id=str(info.hospital_id), min_cell=min_cell)
        node.node.y["test"] = labels
        got = http.post("/v1/evaluate", json={"weights": w, "model": "logreg"}).json()
        assert (got["n"], got["prevalence"]) == ((n, labels.mean()) if released else (None, None))
        assert ("auroc" in got) == (0 < labels.sum() < n)  # the metrics still leave


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _tls(trust, cert=None) -> ssl.SSLContext:
    ctx = ssl.create_default_context(cafile=trust)
    if cert:
        ctx.load_cert_chain(f"{cert}.pem", f"{cert}.key")
    return ctx


def test_nodes_over_mutual_tls_answer_only_the_coordinator(network, frames, tmp_path):
    """Real `harmonifl node serve` processes with mutual TLS: a study over HTTPS gives the simulator's model, and
    the nodes drop every caller that lacks the coordinator's certificate."""
    hospitals, net_dir, pk = network[:3], pathlib.Path(network[0].db_path).parents[1], tmp_path / "pki"
    cli.main(["pki", "init", "--network", str(net_dir), "--out", str(pk)])
    if os.name == "posix":  # Windows has no mode bits; there the folder's permissions apply
        assert all(k.stat().st_mode & 0o077 == 0 for k in pk.glob("*.key"))  # private keys: owner only
    with pytest.raises(SystemExit):  # half the TLS flags must not mean plain HTTP
        cli.main(["node", "serve", "--network", str(net_dir), "--hospital", "1", "--tls-cert", str(pk / "x.pem")])
    procs, entries = [], []
    try:
        for i in hospitals:
            port, own = _free_port(), pk / f"hospital-{i.hospital_id}"
            procs.append(subprocess.Popen(
                [sys.executable, "-m", "harmonifl.cli", "node", "serve", "--network", str(net_dir),
                 "--hospital", str(i.hospital_id), "--port", str(port), "--ledger", str(tmp_path / f"{own.name}.jsonl"),
                 "--tls-cert", f"{own}.pem", "--tls-key", f"{own}.key", "--tls-ca", str(pk / "ca.pem")]))
            entries.append({"url": f"https://127.0.0.1:{port}", "ca": "pki/ca.pem", "cert": "pki/coordinator.pem",
                            "key": "pki/coordinator.key"})
        (tmp_path / "nodes.json").write_text(json.dumps(entries))
        clients = coordinator.load_nodes(tmp_path / "nodes.json")
        for c in clients:  # wait until each node answers
            for _ in range(600):
                try:
                    c.get("/info")
                    break
                except httpx.TransportError:
                    time.sleep(0.1)
        cfg = fl.FLConfig(mode="flat", rounds=1, region_rounds=1, secagg="regional", min_k=3, lr=0.3)
        net = coordinator.run(clients, cfg, log=lambda *_: None)
        sim = fl.run([fl.Node(i, frames[i.hospital_id]) for i in hospitals], cfg)
        np.testing.assert_allclose(net.weights, sim.weights, atol=1e-6)

        url, other = entries[0]["url"] + "/v1/info", tmp_path / "other"
        pki.init(other, [i.hospital_id for i in hospitals])  # a second, unrelated network
        for caller in (_tls(pk / "ca.pem"), _tls(pk / "ca.pem", other / "coordinator"),  # no certificate; another CA's
                       _tls(pk / "ca.pem", pk / f"hospital-{hospitals[1].hospital_id}")):  # a hospital's own
            with pytest.raises(httpx.TransportError):
                httpx.get(url, verify=caller)
        with pytest.raises(httpx.ConnectError, match="CERTIFICATE_VERIFY_FAILED"):  # its node isn't in our network
            httpx.get(url, verify=_tls(other / "ca.pem", other / "coordinator"))
        assert clients[0].get("/info")["hospital_id"] == hospitals[0].hospital_id  # still up: TLS refused them
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            p.wait()


def test_coordinator_accepts_a_node_only_as_the_hospital_its_certificate_names(network, tmp_path, serve):
    """Every node certificate comes from one CA and names the same hosts, so TLS alone accepts any node's key for
    any hospital. The coordinator refuses a node that reports another hospital than its certificate names, a
    certificate that changes partway through, and one hospital answering twice, before anything is released."""
    a, b = network[:2]
    net_dir, pk = pathlib.Path(a.db_path).parents[1], tmp_path / "pki"
    pki.init(pk, [i.hospital_id for i in network])
    procs, urls, ledgers, opened = [], {}, [], []
    try:
        for name, served, cert in (("a", a, a), ("b", b, b), ("a with b's key", a, b)):
            port, key = _free_port(), pk / f"hospital-{cert.hospital_id}"
            ledgers.append(tmp_path / f"node{len(procs)}.jsonl")
            procs.append(subprocess.Popen(
                [sys.executable, "-m", "harmonifl.cli", "node", "serve", "--network", str(net_dir), "--hospital",
                 str(served.hospital_id), "--port", str(port), "--ledger", str(ledgers[-1]),
                 "--tls-cert", f"{key}.pem", "--tls-key", f"{key}.key", "--tls-ca", str(pk / "ca.pem")]))
            urls[name] = f"https://127.0.0.1:{port}"
        for url in urls.values():  # wait until each node answers; TLS accepts all three, the impostor included
            for _ in range(600):
                try:
                    httpx.get(url + "/v1/info", verify=_tls(pk / "ca.pem", pk / "coordinator")).raise_for_status()
                    break
                except httpx.TransportError:
                    time.sleep(0.1)

        def nodes(*names):
            entries = [{"url": urls[n], "ca": "pki/ca.pem", "cert": "pki/coordinator.pem", "key": "pki/coordinator.key"}
                       for n in names]
            (tmp_path / "nodes.json").write_text(json.dumps(entries))
            opened.extend(coordinator.load_nodes(tmp_path / "nodes.json"))
            return opened[-len(names):]

        cfg = fl.FLConfig(mode="flat", rounds=1, secagg="all", lr=0.3)
        with pytest.raises(coordinator.NodeIdentityError, match=f"reports hospital {a.hospital_id}.*names hospital "
                                                                f"{b.hospital_id}"):
            coordinator.run(nodes("a", "b", "a with b's key"), cfg, log=lambda *_: None)
        with pytest.raises(coordinator.NodeIdentityError, match=f"h{a.hospital_id:03d} answered for 2 entries"):
            coordinator.run(nodes("b", "a", "a"), cfg, log=lambda *_: None)
        client = nodes("a")[0]
        assert client.get("/info")["hospital_id"] == client.hospital == a.hospital_id
        client.http.base_url = urls["b"]  # the same client now reaches another hospital's node
        with pytest.raises(coordinator.NodeIdentityError, match=f"hospital {b.hospital_id}'s certificate"):
            client.get("/info")
        urls["plain"] = serve(create_app(HospitalNode(a, None, tmp_path / "plain.jsonl")))[0]
        with pytest.raises(coordinator.NodeIdentityError, match="without a hospital node certificate"):
            nodes("plain")[0].get("/info")  # the network's CA was given, so plain HTTP is no answer
        assert not [e for p in ledgers for e in Ledger(p).entries() if e["kind"] != "policy"]  # nothing released
    finally:
        for c in opened:  # a TLS connection left open holds up a node's shutdown for 30 s
            c.http.close()
        for p in procs:
            p.terminate()
        for p in procs:
            p.wait()


def _public(pem_or_key) -> bytes:
    key = pem_or_key.public_key()
    return key.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)


def test_each_hospital_can_keep_its_own_key_and_send_only_a_signing_request(network, tmp_path, capsys):
    """A hospital and the coordinator make their own keys and send only signing requests. `pki init` signs those
    keys without seeing them, shows the same fingerprints the senders were shown, and makes keys only for the
    others; a real node process then serves mutual TLS with its own key, and the coordinator talks to it with its own."""
    a, b = network[:2]
    net_dir, name = pathlib.Path(a.db_path).parents[1], f"hospital-{a.hospital_id}"
    cli.main(["pki", "request", "--hospital", str(a.hospital_id), "--out", str(tmp_path / "at-a")])
    cli.main(["pki", "request", "--coordinator", "--out", str(tmp_path / "at-coordinator")])
    told = re.findall(r"sha256:(\w+)", capsys.readouterr().out)  # what each sender reads out
    (tmp_path / "requests").mkdir()
    for csr in (tmp_path / "at-a" / f"{name}.csr", tmp_path / "at-coordinator" / "coordinator.csr"):
        shutil.copy(csr, tmp_path / "requests")
    pk = tmp_path / "pki"
    cli.main(["pki", "init", "--network", str(net_dir), "--out", str(pk), "--requests", str(tmp_path / "requests")])
    assert re.findall(r"sha256:(\w+)", capsys.readouterr().out) == told
    assert not (pk / f"{name}.key").exists() and not (pk / "coordinator.key").exists()  # never left their owners
    assert (pk / f"hospital-{b.hospital_id}.key").exists()  # no request from b: made here, as without --requests
    for stem, home in ((name, "at-a"), ("coordinator", "at-coordinator")):
        cert = x509.load_pem_x509_certificate((pk / f"{stem}.pem").read_bytes())
        key = serialization.load_pem_private_key((tmp_path / home / f"{stem}.key").read_bytes(), None)
        assert _public(cert) == _public(key)
        if os.name == "posix":
            assert (tmp_path / home / f"{stem}.key").stat().st_mode & 0o077 == 0

    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "harmonifl.cli", "node", "serve", "--network", str(net_dir), "--hospital",
         str(a.hospital_id), "--port", str(port), "--ledger", str(tmp_path / "a.jsonl"), "--tls-cert",
         str(pk / f"{name}.pem"), "--tls-key", str(tmp_path / "at-a" / f"{name}.key"), "--tls-ca", str(pk / "ca.pem")])
    try:
        (tmp_path / "nodes.json").write_text(json.dumps([{"url": f"https://127.0.0.1:{port}", "ca": "pki/ca.pem",
                                                          "cert": "pki/coordinator.pem",
                                                          "key": "at-coordinator/coordinator.key"}]))
        client = coordinator.load_nodes(tmp_path / "nodes.json")[0]
        for _ in range(600):
            try:
                info = client.get("/info")
                break
            except httpx.TransportError:
                time.sleep(0.1)
        assert info["hospital_id"] == client.hospital == a.hospital_id
        client.http.close()
    finally:
        proc.terminate()
        proc.wait()


def test_pki_signs_only_sound_requests_and_decides_what_each_certificate_may_do(network, tmp_path):
    """A request filed under another hospital's name, with a broken signature or with another kind of key stops
    `init` before it writes anything. A request asking for a CA or a client certificate gets neither: the CA
    takes only the key from it, so a hospital still can't call another hospital's node."""
    ids = [i.hospital_id for i in network]
    last, first = f"hospital-{ids[-1]}", f"hospital-{ids[0]}"  # the last is issued after every other hospital

    def csr_for(subject, key=None, *extensions):
        builder = x509.CertificateSigningRequestBuilder().subject_name(
            x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, subject)]))
        for ext, critical in extensions:
            builder = builder.add_extension(ext, critical=critical)
        return builder.sign(key or ec.generate_private_key(ec.SECP256R1()), hashes.SHA256())

    def init_with(csr, tag):  # `csr` filed as the last hospital's request
        (tmp_path / f"req-{tag}").mkdir()
        (tmp_path / f"req-{tag}" / f"{last}.csr").write_bytes(csr.public_bytes(serialization.Encoding.PEM))
        pki.init(tmp_path / f"pki-{tag}", ids, requests=tmp_path / f"req-{tag}")
        return tmp_path / f"pki-{tag}"

    good = csr_for(last).public_bytes(serialization.Encoding.DER)
    broken = x509.load_der_x509_csr(good[:-1] + bytes([good[-1] ^ 1]))  # last byte of the signature flipped
    for tag, csr, why in (("other name", csr_for(first), f"is for 'CN={first}', not {last}"),
                          ("broken", broken, "signature doesn't match"),
                          ("P-384", csr_for(last, ec.generate_private_key(ec.SECP384R1())), "uses P-256 keys")):
        with pytest.raises(SystemExit, match=why):
            init_with(csr, tag)
        assert list((tmp_path / f"pki-{tag}").iterdir()) == []  # nothing written, for any hospital

    out = init_with(csr_for(last, None, (x509.BasicConstraints(ca=True, path_length=None), True),
                            (x509.ExtendedKeyUsage([ExtendedKeyUsageOID.CLIENT_AUTH]), False)), "greedy")
    cert = x509.load_pem_x509_certificate((out / f"{last}.pem").read_bytes())
    assert cert.extensions.get_extension_for_class(x509.BasicConstraints).value.ca is False
    assert list(cert.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value) == [ExtendedKeyUsageOID.SERVER_AUTH]


@pytest.mark.parametrize("real_training", [False, True], ids=["counted", "optimizer"])
def test_training_budget_across_http_setups(network, tmp_path, monkeypatch, real_training):
    """Exercise real HTTP handlers and aggregate three synthetic nodes, counting optimizer calls."""
    calls = []

    original_train = fl.local_train

    def one_step(node, weights, cfg, round_seed):
        assert round_seed is None and node.sigma > 0 and cfg.dp.delta == 1e-5
        calls.append(node.id)
        if real_training:
            return original_train(node, weights, cfg, round_seed)
        node.steps += 1
        return weights

    monkeypatch.setattr(fl, "local_train", one_step)
    sites = network[:3]
    policies = {i.hospital_id: Policy(hospital_id=str(i.hospital_id), max_training_epsilon=3)
                for i in sites}
    clients = {c.get("/info")["node_id"]: c for c in _clients(sites, tmp_path, policies)}
    cfg = fl.FLConfig(rounds=1, batch_size=10000, dp=DPConfig(3, delta=0.5, noise_multiplier=0))
    f = len(fl.FEATURES)
    args = {"weights": [0.0] * (f + 1)}
    for c in clients.values():
        c.post("/normalize", {"mean": [0.0] * f, "std": [1.0] * f})
        c.post("/train/setup", {"cfg": cfg_to_dict(cfg)})
    coordinator.secure_sum(clients, "train", "first", args)
    for c in clients.values():
        c.post("/train/setup", {"cfg": cfg_to_dict(cfg)})
    with pytest.raises(coordinator.NodeRefused, match="max_training_epsilon"):
        coordinator.secure_sum(clients, "train", "retry", args)
    assert sorted(calls) == sorted(clients)
    for i in sites:
        ledger = Ledger(tmp_path / f"h{i.hospital_id}.ledger.jsonl")
        charges = [e for e in ledger.entries() if e["kind"] == "dp_training"]
        assert ledger.verify() and len(charges) == 1
        assert 0 < charges[0]["epsilon"] <= 3
        assert clients[charges[0]["node"]].get("/train/epsilon")["epsilon"] == charges[0]["epsilon"]
    restarted = _clients(sites[:1], tmp_path, policies)[0]
    spent = restarted.get("/train/epsilon")["epsilon"]
    assert 0 < spent <= 3
    for plan, rule in [({}, "require_dp_training"), ({"dp": {"epsilon": 10 ** 400}}, "max_training_epsilon")]:
        with pytest.raises(coordinator.NodeRefused, match=rule):
            restarted.post("/train/setup", {"cfg": plan})
        assert restarted.get("/train/epsilon")["epsilon"] == spent
