from harmonifl.generalize import Consent, permitted_mapping, verify_substitution


def test_ancestor_and_cohort_are_separate_checks():
    consent = Consent("icu", True, frozenset({2, 3}))
    relation = {1: (2, 3), 4: (3,)}
    assert permitted_mapping({1, 4}, {1, 2}, relation, {2, 3}, consent, "icu") == {1: 2, 4: 3}
    assert verify_substitution({1: 3}, {1}, {1, 2}, relation, {3}) == (1, "cohort changed")
    assert verify_substitution({1: 9}, {1}, set(), relation, {9}) == (1, "unrelated code")
    assert permitted_mapping({1, 4}, {1, 2}, relation, {3}, consent, "icu") is None


def test_consent_is_required_for_the_specific_use():
    for c in (None, Consent("icu", False, frozenset({1})), Consent("other", True, frozenset({1}))):
        assert permitted_mapping({1}, {1}, {}, {1}, c, "icu") is None
