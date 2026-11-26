import pandas as pd
import pytest

import synaptome as syn
from synaptome import datasets
from synaptome.study import Dim

pytestmark = pytest.mark.filterwarnings("ignore::synaptome.InferenceNotice")


@pytest.fixture(scope="module")
def trials():
    return datasets.repeated_trials(n_per_group=3, n_trials=2)


@pytest.fixture(scope="module")
def crossover():
    return datasets.crossover(n_subjects=6)


@pytest.fixture(scope="module")
def methods():
    return datasets.method_comparison(n_subjects=5, n_sources=20, n_missing=1)


@pytest.fixture
def sessions():
    """subject > session, condition stored at session (below the subject)."""
    s = syn.Study()
    s.units.define("subject > session")
    s.add_units("subject", pd.DataFrame({"subject": ["a", "b"], "age": [30, 40]}))
    s.add_units(
        "session",
        pd.DataFrame(
            {"subject": ["a", "a", "b", "b"], "session": [1, 2, 1, 2], "condition": ["u", "v", "u", "v"]}
        ),
    )
    s.add(
        "score",
        pd.DataFrame(
            {"subject": ["a", "a", "b", "b"], "session": [1, 2, 1, 2], "score": [1.0, 2.0, 3.0, 4.0]}
        ),
    )
    return s


# -- Pseudo-replication and where the factor lives ----------------------------------------------


def test_factor_above_the_unit_asks_for_reduce(trials):
    q = trials.compare("erp", by="group", subset={"time": 300})
    with pytest.raises(
        ValueError, match=r"'group' is a subject-level factor: all trials of one subject share it"
    ):
        _ = q.design
    with pytest.raises(ValueError, match=r"reduce=\{'trial': 'mean'\}"):
        _ = q.data


def test_unreduced_level_below_the_unit(trials):
    q = trials.compare("erp", by="group", subset={"time": 300}, unit="subject")
    with pytest.raises(
        ValueError, match=r"'erp' is measured per trial, below the unit 'subject'.*pseudo-replication"
    ):
        _ = q.design


def test_factor_below_the_unit(sessions):
    q = sessions.compare("score", by="condition", reduce={"session": "mean"})
    with pytest.raises(
        ValueError, match=r"'condition' is stored at level 'session', below the unit 'subject'"
    ):
        _ = q.design
    ok = sessions.compare("score", by="condition", unit="session")  # sessions as the units: the user's choice
    assert ok.design.paired is False


def test_unit_must_be_at_or_above_the_outcome(sessions):
    sessions.add("mood", pd.DataFrame({"subject": ["a", "b"], "mood": [1.0, 2.0]}))
    q = sessions.compare("mood", by="age", unit="session")
    with pytest.raises(
        ValueError, match=r"unit='session' isn't 'mood''s level 'subject' or a level above it"
    ):
        _ = q.design


def test_crossed_level_needs_an_explicit_unit():
    study = datasets.crossed(n_subjects=3, n_stimuli=4, n_repeats=1)
    q = study.compare("rt", by="condition", reduce={"trial": "mean"})
    with pytest.raises(ValueError, match=r"level 'trial', which has several parents.*unit='subject'"):
        _ = q.design


def test_unused_dimension_must_be_reduced_or_subset(methods):
    q = methods.compare("error", by="method", reduce={"source": "median"})
    with pytest.raises(
        ValueError, match=r"dimension 'sensors' with 3 coordinates.*subset=\{'sensors'.*reduce="
    ):
        _ = q.design


def test_factor_must_be_categorical():
    study = datasets.case_control(n_per_group=3)
    q = study.compare("score", by="age")
    with pytest.raises(ValueError, match=r"by='age' is a int variable without categories"):
        _ = q.design


def test_factor_with_dimensions_or_unknown(methods, crossover):
    q = methods.compare("depth", by="accepted", reduce={"source": "mean"})
    with pytest.raises(ValueError, match=r"by='accepted' has dimensions \['method'\]"):
        _ = q.design
    with pytest.raises(ValueError, match=r"by='nope' is neither a dimension of 'score'"):
        crossover.compare("score", by="nope")


# -- Groups, reference and pairs ---------------------------------------------------------------


def test_reference_and_pairs_must_name_existing_groups(crossover):
    with pytest.raises(ValueError, match=r"reference='nope' isn't among the levels of 'condition'"):
        _ = crossover.compare("score", by="condition", reference="nope").design
    with pytest.raises(ValueError, match=r"Group 'nope' in `pairs` isn't among the levels"):
        _ = crossover.compare("score", by="condition", pairs=[("drug", "nope")]).design
    with pytest.raises(ValueError, match="Give `reference` or `pairs`, not both"):
        crossover.compare("score", by="condition", reference="drug", pairs=[("drug", "placebo")])


def test_groups_removed_by_subset_are_unknown(crossover):
    q = crossover.compare("score", by="condition", subset={"condition": "drug"})
    with pytest.raises(ValueError, match=r"Only 1 level of 'condition' is left"):
        _ = q.design


def test_empty_after_subset(crossover):
    with pytest.raises(ValueError, match=r"No values of 'score' are left after `subset`"):
        _ = crossover.compare("score", by="condition", subset={"subject": "s99"}).design


# -- along and unit=<dimension> ------------------------------------------------------------------


@pytest.fixture
def channels():
    s = syn.Study()
    s.units.define("subject")
    s.variables.define("amp", level="subject", dims=["cond", Dim("channel", scale="nominal")], scale="ratio")
    s.add(
        "amp",
        pd.DataFrame(
            {
                "subject": ["a"] * 4 + ["b"] * 4,
                "cond": ["u", "u", "v", "v"] * 2,
                "channel": [1, 2, 1, 2] * 2,
                "amp": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            }
        ),
    )
    return s


def test_along_needs_an_ordered_dimension(channels):
    q = channels.compare_along("amp", by="cond", along="channel")
    with pytest.raises(ValueError, match=r"along='channel' needs an ordered dimension.*is nominal"):
        _ = q.design


def test_along_must_be_a_dimension_kept():
    study = datasets.longitudinal(n_per_group=2)
    with pytest.raises(ValueError, match=r"along='time' isn't a dimension of 'weight'"):
        study.compare_along("weight", by="group", along="time")
    q = study.compare_along("weight", by="group", along="week", reduce={"week": "mean"})
    with pytest.raises(ValueError, match=r"Can't reduce 'week': it is the question's `along`"):
        _ = q.design


def test_unit_dimension_needs_order_and_one_unit(channels):
    with pytest.raises(ValueError, match=r"unit='channel' pairs observations.*nominal"):
        _ = channels.compare("amp", by="cond", unit="channel", subset={"subject": "a"}).design
    tp = datasets.timepoint_pairing(n_subjects=2, n_times=10)
    with pytest.raises(
        ValueError, match=r"within one subject, but 2 subject units are left.*subset=\{'subject'"
    ):
        _ = tp.compare("correlation", by="method", unit="time").design
    with pytest.raises(ValueError, match=r"by='group'|neither a dimension"):
        tp.compare("correlation", by="group", unit="time")


# -- subset and reduce names ---------------------------------------------------------------------


def test_subset_and_reduce_names_are_checked(methods, trials):
    with pytest.raises(ValueError, match=r"subset key 'nope' is neither a dimension of 'error'"):
        _ = methods.compare("error", by="method", subset={"nope": 1}, reduce={"source": "median"}).design
    with pytest.raises(ValueError, match=r"subset on 'accepted': it has dimensions"):
        _ = methods.compare(
            "error", by="method", subset={"accepted": True, "sensors": "eeg"}, reduce={"source": "median"}
        ).design
    with pytest.raises(ValueError, match=r"`reduce` names \['nope'\]"):
        _ = methods.compare(
            "error", by="method", subset={"sensors": "eeg"}, reduce={"source": "median", "nope": "mean"}
        ).design
    with pytest.raises(ValueError, match="Unknown reducer 'avg'"):
        methods.compare("error", by="method", reduce={"source": "avg"})
    with pytest.raises(ValueError, match=r"Can't reduce 'method': it is the question's `by`"):
        _ = methods.compare(
            "error", by="method", subset={"sensors": "eeg"}, reduce={"source": "median", "method": "mean"}
        ).design


def test_subset_variable_below_the_outcome(sessions):
    sessions.add("mood", pd.DataFrame({"subject": ["a", "b"], "mood": [1.0, 2.0]}))
    q = sessions.compare("mood", by="age", subset={"condition": "u"})
    with pytest.raises(
        ValueError, match=r"subset on 'condition': it is at level 'session', which isn't 'subject'"
    ):
        _ = q.design


# -- The design's description --------------------------------------------------------------------


def test_repr_uses_statistical_words(methods):
    q = methods.compare(
        "error",
        by="method",
        reference="proposed",
        subset={"sensors": "eeg"},
        reduce={"source": "median"},
        higher_is_better=False,
    )
    text = repr(q.design)
    assert "(paired)" in text
    assert "a within-subject factor (a dimension of 'error')" in text
    assert "proposed - alternative (n=4)" in text
    assert "lower is better" in text
    assert "ratio scale" in text and "(assumed)" not in text


def test_between_and_crossed_descriptions():
    cc = datasets.case_control(n_per_group=3).compare("score", by="group")
    assert "a between-subject factor (a variable at level 'subject')" in repr(cc.design)
    crossed = datasets.crossed(n_subjects=3, n_stimuli=4, n_repeats=1)
    q = crossed.compare("rt", by="condition", reduce={"trial": "mean"}, unit="subject")
    assert "crossed with 'subject'" in repr(q.design)


def test_scale_assumed_when_undeclared():
    s = syn.Study()
    s.add(
        "x", pd.DataFrame({"subject": ["a", "b"], "g": ["u", "v"], "x": [1, 2]}), level="subject", dims=["g"]
    )
    design = s.compare("x", by="g").design
    assert design.scale == "interval" and design.scale_assumed
    assert "interval (assumed) scale" in repr(design)


def test_binary_outcome():
    crossed = datasets.crossed(n_subjects=3, n_stimuli=4, n_repeats=1)
    q = crossed.compare("correct", by="condition", reduce={"trial": "mean"}, unit="subject")
    assert not q.design.binary  # proportions correct per subject
    assert q.design.scale == "ratio"
    per_trial = crossed.compare("correct", by="condition", unit="stimulus", reduce={"trial": "first"})
    with pytest.raises(ValueError, match="units have no order"):
        _ = per_trial.design
    one = crossed.compare("correct", by="condition", subset={"subject": "s01", "trial": 1}, unit="trial")
    with pytest.raises(ValueError, match="'condition' is a stimulus-level factor"):
        _ = one.design
