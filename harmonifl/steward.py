"""Local single-writer console for one synthetic node. Bind only to 127.0.0.1.

Pass a mapping of study names to descriptions, a Ledger, the node Policy
and a random ASCII password to console(). Use the account 'steward'.
The scheduler must call approved() before each study. No remote deployment.
"""
import html
import json
import secrets
from threading import Lock

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.security import HTTPBasic


def approved(ledger, policy, study, description):
    if not policy.participate or not ledger.verify():
        return False
    for e in reversed(ledger.entries()):
        if e["kind"] == "study_decision" and e["hospital"] == policy.hospital_id and e["study"] == study:
            return e["approved"] and e["policy_hash"] == policy.digest and e["description"] == description
    return False


def console(studies, ledger, policy, password):
    if len(password) < 24 or not password.isascii() or not policy.hospital_id:
        raise ValueError("Supply a named node and a random ASCII password of at least 24 characters")
    studies = dict(studies)
    csrf = secrets.token_urlsafe(32)
    lock = Lock()

    def authorize(credentials=Depends(HTTPBasic())):
        if credentials.username != "steward" or not secrets.compare_digest(credentials.password, password):
            raise HTTPException(401, headers={"WWW-Authenticate": "Basic"})

    app = FastAPI(dependencies=[Depends(authorize)], docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/", response_class=HTMLResponse)
    def home():
        parts = ["<h1>Study decisions at " + html.escape(policy.hospital_id) + "</h1>"]
        for i, (name, description) in enumerate(studies.items()):
            status = "Approved" if approved(ledger, policy, name, description) else "Blocked"
            parts.append(f"<h2>{html.escape(name)} ({status})</h2><p>{html.escape(description)}</p>"
                         f'<form method="post" action="decision/{i}">'
                         f'<input type="hidden" name="csrf" value="{csrf}">'
                         '<button name="choice" value="yes">Approve</button>'
                         '<button name="choice" value="no">Refuse</button></form>')
        parts.append("<pre>" + html.escape(ledger.privacy_statement()) + "</pre><h2>Ledger</h2>")
        parts.extend("<pre>" + html.escape(json.dumps(e, indent=2)) + "</pre>" for e in ledger.entries())
        return HTMLResponse("".join(parts), headers={"Cache-Control": "no-store",
                            "Content-Security-Policy": "default-src 'none'; form-action 'self'; frame-ancestors 'none'"})

    @app.post("/decision/{index}")
    async def decide(index: int, request: Request):
        from urllib.parse import parse_qs
        from fastapi.responses import RedirectResponse
        fields = parse_qs((await request.body()).decode("ascii", errors="replace"))
        if fields.get("csrf") != [csrf] or fields.get("choice") not in (["yes"], ["no"]):
            raise HTTPException(403)
        if not 0 <= index < len(studies):
            raise HTTPException(404)
        name = list(studies)[index]
        allow = fields["choice"] == ["yes"]
        with lock:
            if not ledger.verify() or (allow and not policy.participate):
                raise HTTPException(409)
            ledger.append("study_decision", hospital=policy.hospital_id, study=name, description=studies[name],
                          approved=allow, policy_hash=policy.digest)
        return RedirectResponse(request.scope.get("root_path", "") + "/", status_code=303)

    return app
