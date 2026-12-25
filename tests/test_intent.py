import pytest
from harmonifl.intent import suggest
from harmonifl.policy import Policy


@pytest.mark.parametrize("text,groups", [
    ("How many patients are in the ICU cohort?", []),
    ("Count patients by sex", ["sex"]),
    ("Count patients by age group", ["age_band"]),
    ("Patient count by age and sex", ["age_band", "sex"]),
    ("How many patients by mortality outcome", ["died"]),
])
def test_preview(text, groups):
    out = suggest(text, Policy(min_age_band_years=20))
    assert out["requires_confirmation"] and out["query"]["group_by"] == groups
    assert out["query"]["age_band_years"] == 20


def test_unsupported_filters_and_refusals():
    for text in ("How many diabetic patients?", "Patients aged 65+", "How many patients returned in 30 days?",
                 "Count patients by", "Count patients by ethnicity", "Give names"):
        assert suggest(text, Policy())["decision"] == "clarify"
    assert suggest("count patients", Policy(participate=False))["decision"] == "refuse"
    assert suggest("count patients", Policy(), spent=1.0)["decision"] == "refuse"
