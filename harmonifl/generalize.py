"""Finite verification of concept substitutions over an approved vocabulary.

The caller supplies the authorized local ancestor relation and an exhaustive
study code domain. A proof is relative to those inputs, not a clinical judgment.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Consent:
    purpose: str
    permitted: bool
    allowed_codes: frozenset[int]


def verify_substitution(mapping, domain, included, ancestors, allowed):
    """Check totality, valid ancestors and cohort membership for every source.

    Return the first counterexample. included is the predicate's extension
    over both original and proposed codes.
    """
    for source in sorted(domain):
        if source not in mapping:
            return source, "missing mapping"
        target = mapping[source]
        if target not in allowed:
            return source, "policy"
        if source != target and target not in ancestors.get(source, ()):
            return source, "unrelated code"
        if (source in included) != (target in included):
            return source, "cohort changed"
    return None


def permitted_mapping(domain, included, ancestors, policy_codes, consent, purpose):
    """Choose the coarsest approved option per source, or suppress the release."""
    if not consent or not consent.permitted or not purpose or purpose != consent.purpose:
        return None
    allowed = policy_codes & consent.allowed_codes
    domain = set(domain)
    result = {}
    for source in sorted(domain):
        # The Athena loader returns nearest ancestors first.
        for candidate in (*reversed(ancestors.get(source, ())), source):
            if candidate in allowed and (candidate in included) == (source in included):
                result[source] = candidate
                break
    if verify_substitution(result, domain, included, ancestors, allowed) is not None:
        return None
    return result
