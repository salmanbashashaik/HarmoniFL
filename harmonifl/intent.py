"""Suggest an aggregate from a short ICU cohort question, entirely offline.

The TF-IDF example matcher proposes a grouping. A separate check requires
agreement with explicit wording and site policy. Never execute a proposal
before the researcher accepts the interpretation. No patient rows are read.
"""
import re

from sklearn.feature_extraction.text import TfidfVectorizer

from .policy import Policy, PolicyRefusal
from .query import CountQuery

EXAMPLES = {
    (): ["how many patients are in the icu cohort", "total number of patients", "count ICU patients"],
    ("age_band",): ["count patients by age group", "how many patients by age band"],
    ("sex",): ["count patients by sex", "number of patients by sex"],
    ("died",): ["count patients by survival status", "how many patients by mortality outcome"],
    ("age_band", "sex"): ["patient count by age and sex", "count patients by sex and age group"],
}
PHRASES = [(q, dims) for dims, questions in EXAMPLES.items() for q in questions]
VECTORS = TfidfVectorizer(ngram_range=(1, 2))
INDEX = VECTORS.fit_transform(q for q, _ in PHRASES)
GROUPS = {"age_band": r"\bage\b", "sex": r"\bsex\b", "died": r"\b(mortality|survival)\b"}


def suggest(question: str, policy: Policy, *, epsilon=0.1, spent=0.0):
    """Return a preview only. Budget enforcement remains at the hospital."""
    from .policy import CountBudget

    try:
        CountBudget(policy, spent).spend(epsilon)
    except PolicyRefusal as exc:
        return {"decision": "refuse", "reason": exc.rule}
    text = question.lower().strip().rstrip("?.")
    # A diagnosis, interval or restriction cannot be silently dropped.
    allowed = set(VECTORS.get_feature_names_out()) | {"the", "a", "of", "icu", "in", "and", "are", "how"}
    words = re.findall(r"[a-z]+", text)
    if (not re.fullmatch(r"[a-z ]+", text) or set(words) - allowed or
            not re.search(r"\b(how many|count|number|total)\b", text)):
        return {"decision": "clarify", "reason": "Confirm the cohort, filters and count requested."}
    scores = (INDEX @ VECTORS.transform([text]).T).toarray().ravel()
    idx = int(scores.argmax())
    dims = PHRASES[idx][1]
    explicit = tuple(k for k, pattern in GROUPS.items() if re.search(pattern, text))
    if (scores[idx] < 0.45 or dims != explicit or ("by" in words) != bool(dims)
            or not {"patients", "patient"}.intersection(words)):
        return {"decision": "clarify", "reason": "Which groups, if any, should the count distinguish?"}
    q = CountQuery(group_by=dims, age_band_years=policy.min_age_band_years, epsilon=epsilon)
    return {"decision": "preview", "query": q.to_dict(), "requires_confirmation": True,
            "reason": "Only the requested grouping is included. Confirm the site age width and first-stay cohort."}


def network_preview(question, network, epsilon=0.1, ledger_path=None):
    """Plan one common grouping across participating sites. No database connections."""
    from .ledger import Ledger
    from .network import load_registry
    from .policy import CountBudget, load_policies

    ids = [str(n.hospital_id) for n in load_registry(network)]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected a nonempty network with distinct hospitals")
    policies = load_policies(network / "policies", ids)
    path = ledger_path or network.parent / "ledger.jsonl"
    if ledger_path is not None and not path.is_file():
        raise FileNotFoundError("Specified ledger does not exist")
    ledger = Ledger(path, read_only=True) if path.exists() else None
    plans, refused = [], {}
    for hospital, policy in policies.items():
        spent = CountBudget.from_ledger(policy, ledger, hospital).spent if ledger else 0.0
        decision = suggest(question, policy, epsilon=epsilon, spent=spent)
        if decision["decision"] == "clarify":
            return decision
        if decision["decision"] == "refuse":
            refused[hospital] = decision["reason"]
        else:
            plans.append(decision["query"])
    scope = {"eligible_sites": len(plans), "refusals": refused,
             "budget_source": "existing ledger" if ledger else "no prior ledger found"}
    if not plans:
        return {"decision": "refuse", **scope}
    query = plans[0].copy()
    if "age_band" in query["group_by"]:
        query["age_band_years"] = max(plan["age_band_years"] for plan in plans)
    return {"decision": "preview", "requires_confirmation": True, "query": query, **scope,
            "reason": "Confirm grouping, eligible sites and the first-stay cohort. "
                      "The query will check policy and budget again before release."}
