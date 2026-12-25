"""Prepare isolated read-only mounts for four synthetic sites.

Run harmonifl build-synthetic --out runs/compose --small, then
python scripts/compose_demo.py && docker compose up --build --exit-code-from coordinator
Keep the generated run directory private. Each invocation replaces the demo tokens.
"""
import json
import secrets
from pathlib import Path


def prepare(root):
    network = root / "network"
    if (network / "SOURCE").read_text().strip() != "synthetic":
        raise ValueError("Compose demo requires a synthetic registry")
    registry = {r["hospital_id"]: r for r in json.loads((network / "registry.json").read_text())}
    clients = []
    for i in range(1, 5):
        site = root / f"site{i}"
        site.mkdir(exist_ok=True, mode=0o700)
        (site / "logs").mkdir(exist_ok=True)
        db = network / f"h{i:03d}" / "omop.duckdb"
        if not db.is_file():
            raise FileNotFoundError(db)
        row = {**registry[i], "db_path": "/network/omop.duckdb"}
        (site / "registry.json").write_text(json.dumps([row]))
        token = secrets.token_urlsafe(32)
        (site / "token.env").write_text(f"HARMONIFL_NODE_TOKEN={token}\n")
        clients.append({"url": f"http://hospital{i}:9001", "token": token})
    (root / "run").mkdir(exist_ok=True)
    (root / "nodes.json").write_text(json.dumps(clients))
    (root / "nodes.json").chmod(0o600)


if __name__ == "__main__":
    prepare(Path("runs/compose"))
