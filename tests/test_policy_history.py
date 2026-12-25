from harmonifl.ledger import Ledger
from harmonifl.policy import Policy


def test_policy_changes_remain_attributable_after_restart(tmp_path):
    path = tmp_path / "history"
    for floor in (11, 21):
        policy = Policy(min_cell=floor)
        Ledger(path).append("refusal", hospital="a", reason="count", rule="floor", policy_hash=policy.digest)
    Ledger(path).append("model_release", artifact_id="network", epsilon_max=3., sigma_min=None)
    log = Ledger(path)
    text = log.privacy_statement()
    assert all(Policy(min_cell=floor).digest in text for floor in (11, 21))
    assert "unavailable" in text and log.verify()
