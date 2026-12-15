"""Pipeline replay keeps real residual detection and release gates intact."""

import json

import pytest

from benchmarks import evaluate_public
from benchmarks.run_pipeline import ReplayDetector, run_pipeline, select_neural_predictions
from contextveil.models import ContextVeilError, Entity, ValidationError


class ResidualDetector:
    name = "synthetic"
    contextual = True

    def __init__(self, *, find_remnant=True):
        self.find_remnant = find_remnant
        self.batches = []

    def detect(self, text):
        raise AssertionError("Residual input must use the batch detector")

    def detect_many(self, texts):
        self.batches.append(list(texts))
        return [[Entity(text.index("remnant"), text.index("remnant") + 7, "ID")]
                if self.find_remnant and "remnant" in text else [] for text in texts]


def test_real_residual_candidate_requires_review():
    detector = ResidualDetector()
    report = run_pipeline(["Alice and remnant"], [[Entity(0, 5, "PERSON")]], detector)

    assert report["success"] == [True]
    assert report["auto_release"] == [False]
    assert report["reports"][0]["status"] == "review_required"
    assert report["reports"][0]["residual_candidates"] == 1
    assert report["residual_inputs"] == 1
    assert len(detector.batches) == 1 and len(detector.batches[0]) == 1
    assert "Alice" not in report["outputs"][0]
    assert "Alice" not in json.dumps(report["reports"])
    assert report["errors"] == {}


def test_sequential_detector_really_scans_residual_input():
    class SequentialDetector:
        name = "sequential"
        contextual = True

        def __init__(self):
            self.calls = []

        def detect(self, text):
            self.calls.append(text)
            start = text.find("remnant")
            return [Entity(start, start + 7, "ID")] if start >= 0 else []

    detector = SequentialDetector()
    report = run_pipeline(["Alice and remnant"], [[Entity(0, 5, "PERSON")]], detector)

    assert report["success"] == [True]
    assert report["auto_release"] == [False]
    assert report["reports"][0]["residual_candidates"] == 1
    assert len(detector.calls) == 1 and detector.calls[0].startswith("     ")


def test_each_document_gets_a_fresh_linkage_scope():
    detector = ResidualDetector(find_remnant=False)
    report = run_pipeline(["Alice wrote.", "Alice wrote."],
                          [[Entity(0, 5, "PERSON")], [Entity(0, 5, "PERSON")]], detector)

    assert report["success"] == [True, True]
    assert report["auto_release"] == [True, True]
    assert report["outputs"][0] != report["outputs"][1]
    assert report["residual_inputs"] == 1
    assert len(detector.batches) == 1 and len(detector.batches[0]) == 1


def test_original_candidate_conflict_is_counted_as_failure():
    detector = ResidualDetector()
    report = run_pipeline(["Alice"], [[Entity(0, 3, "PERSON"), Entity(2, 5, "ORG")]], detector)

    assert report["outputs"] == [""]
    assert report["success"] == [False]
    assert report["auto_release"] == [False]
    assert report["errors"] == {"candidate_partial_overlap": 1}
    assert report["preparation_failures"] == {"candidate_partial_overlap": 1}
    assert report["residual_inputs"] == 0
    assert detector.batches == []


def test_strict_replay_and_conflicting_original_cache_fail_closed():
    replay = ReplayDetector({}, True, prepare=False)
    with pytest.raises(ValidationError, match="uncached detector input"):
        replay.detect("private residual")
    with pytest.raises(ContextVeilError, match="conflicting cached predictions"):
        run_pipeline(["Alice", "Alice"], [[Entity(0, 5, "PERSON")], []], ResidualDetector())


def test_neural_selection_uses_threshold_and_regex_rules():
    text = "a@b.co Bob"
    selected = select_neural_predictions([text], [[
        Entity(7, 10, "PERSON", 0.8, "gliner"),
        Entity(0, 1, "ID", 0.2, "gliner"),
    ]], 0.5)

    assert [(entity.start, entity.end, entity.label) for entity in selected[0]] == [
        (0, 6, "EMAIL"), (7, 10, "PERSON")]


def test_neural_selection_includes_valid_cued_dob_and_application_id():
    text = "DOB: 1990-01-02; application no. AB123; DOB: 1990-02-31; application no. ABC"
    selected = select_neural_predictions([text], [[]], 0.5)[0]

    assert [(text[entity.start:entity.end], entity.label) for entity in selected] == [
        ("1990-01-02", "DATE"), ("AB123", "ID")]


def _public_report(tmp_path, monkeypatch, dataset, cases, predictions):
    documents = evaluate_public._documents(cases, dataset == "tab")
    monkeypatch.setattr(evaluate_public, "_baseline_predictions", lambda *args: predictions)
    evaluate_public._evaluate(tmp_path, "dev", dataset, 0.65, "baseline", cases, {}, "synthetic",
                              documents, ResidualDetector(), None, {})
    path = tmp_path / "pipeline-dev" / f"{dataset}_baseline_report.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_propagated_replacements_count_separately_for_each_tab_layer(tmp_path, monkeypatch):
    text = "Alice met Alice Smith."
    cases = [
        {"uid": "doc:1:0", "text": text, "entities": [
            {"start": 0, "end": 5, "label": "PERSON"}, {"start": 10, "end": 15, "label": "PERSON"}]},
        {"uid": "doc:1:1", "text": text, "entities": [{"start": 10, "end": 21, "label": "PERSON"}]},
        {"uid": "doc:1:2", "text": text, "entities": []},
    ]
    report = _public_report(tmp_path, monkeypatch, "tab", cases, [[Entity(0, 5, "ORG")]])
    assert report["detector_scores"]["overall"]["mentions"]["covered"] == 1
    assert report["pipeline"]["status_counts"] == {"checks_passed": 1}
    # Propagation covers both short mentions despite the label mismatch, but leaves Smith.
    assert report["pipeline"]["release_coverage"] == {
        "failed_cases": 0,
        "checks_passed": {
            "cases": 3, "gold_positive_cases": 2, "cases_with_uncovered_mentions": 1,
            "uncovered_case_rate": 0.5, "mentions": {"covered": 2, "total": 3, "recall": 2 / 3},
        },
        "review_required": {
            "cases": 0, "gold_positive_cases": 0, "cases_with_uncovered_mentions": 0,
            "uncovered_case_rate": None, "mentions": {"covered": 0, "total": 0, "recall": None},
        },
    }


def test_failed_and_unannotated_cases_do_not_dilute_release_rates(tmp_path, monkeypatch):
    gold = [{"start": 0, "end": 5, "label": "PERSON"}]
    cases = [
        {"uid": "miss", "text": "Alice left.", "entities": gold},
        {"uid": "empty", "text": "Nothing.", "entities": []},
        {"uid": "review", "text": "Alice and remnant", "entities": gold},
        {"uid": "error", "text": "Alice", "entities": gold},
    ]
    predictions = [[], [], [Entity(0, 5, "PERSON")], [Entity(0, 3, "PERSON"), Entity(2, 5, "ORG")]]
    report = _public_report(tmp_path, monkeypatch, "gretel", cases, predictions)
    coverage = report["pipeline"]["release_coverage"]
    assert coverage["failed_cases"] == 1
    assert coverage["checks_passed"]["cases"] == 2
    assert coverage["checks_passed"]["uncovered_case_rate"] == 1
    assert coverage["checks_passed"]["mentions"] == {"covered": 0, "total": 1, "recall": 0}
    assert coverage["review_required"]["uncovered_case_rate"] == 0
    assert coverage["review_required"]["mentions"] == {"covered": 1, "total": 1, "recall": 1}


def test_no_gold_has_undefined_rates_and_ag_news_is_unscored(tmp_path, monkeypatch):
    run = run_pipeline(["No names."], [[]], ResidualDetector(), gold_layers=[[[]]])
    passed = run["release_coverage"]["checks_passed"]
    assert passed["cases"] == 1 and passed["gold_positive_cases"] == 0
    assert passed["uncovered_case_rate"] is None and passed["mentions"]["recall"] is None
    cases = [{"uid": "news", "text": "No names.", "label": 0}]
    report = _public_report(tmp_path, monkeypatch, "ag_news", cases, [[]])
    assert report["pipeline"]["release_coverage"] is None


def test_coverage_requires_every_character_including_internal_spaces():
    texts = ["ÅB", "Å B"]
    predictions = [[Entity(0, 1, "ID"), Entity(len(text) - 1, len(text), "ID")] for text in texts]
    layers = [[[{"start": 0, "end": len(text), "label": "PERSON"}]] for text in texts]
    run = run_pipeline(texts, predictions, ResidualDetector(), gold_layers=layers)
    passed = run["release_coverage"]["checks_passed"]
    assert passed["mentions"] == {"covered": 1, "total": 2, "recall": 0.5}
    assert passed["cases_with_uncovered_mentions"] == 1
