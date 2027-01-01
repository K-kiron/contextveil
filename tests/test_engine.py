"""Behavioral release checks for the anonymization pipeline."""

import json
import re

import pytest

from contextveil.detectors import GlossaryDetector, RegexDetector
from contextveil.engine import Anonymizer, UtilityCheck, resolve_entities
from contextveil.formats import load_text
from contextveil.models import Entity, ValidationError
from contextveil.policy import Policy


class NoCandidates:
    name = "none"
    contextual = False

    def detect(self, text):
        return []


class FixedCandidates:
    name = "fixed"
    contextual = True

    def __init__(self, candidates):
        self.candidates = candidates

    def detect(self, text):
        return list(self.candidates) if "Alice" in text else []


def _token(text, label="PERSON"):
    tokens = set(re.findall(r"\[\[" + label + r"_\d+_[0-9a-f]+\]\]", text))
    assert len(tokens) == 1
    return tokens.pop()


def test_repeated_mentions_and_explicit_aliases_share_one_token():
    glossary = GlossaryDetector([
        {"value": "Alice Nguyen", "label": "PERSON", "canonical": "person-1"},
        {"value": "Dr. Nguyen", "label": "PERSON", "canonical": "person-1"},
    ])
    source = "Alice Nguyen approved the plan. Dr. Nguyen called Alice Nguyen."
    result = Anonymizer(detector=glossary, policy=Policy(require_contextual=False)).anonymize_text(source)
    token = _token(result.text)
    assert result.text == f"{token} approved the plan. {token} called {token}."
    assert result.report["entities_replaced"] == 3


def test_unselected_negation_amounts_units_and_order_stay_exact():
    source = "Alice did not owe $50.00; 5 mg was given before 2 mg. Alice agreed."

    class AliceDetector:
        name = "synthetic"
        contextual = True

        def detect(self, text):
            return [Entity(match.start(), match.end(), "PERSON")
                    for match in re.finditer(r"\bAlice\b", text)]

    result = Anonymizer(detector=AliceDetector()).anonymize_text(source)
    token = _token(result.text)
    assert result.text.replace(token, "Alice") == source
    assert "did not owe $50.00; 5 mg was given before 2 mg" in result.text
    assert result.report["status"] == "checks_passed"


def test_json_sensitive_numeric_field_changes_type_only_for_that_value():
    source = '{"name":"Alice","age":42,"account_number":12345678,"active":true,"note":"Alice"}'
    result = Anonymizer(detector=NoCandidates(), policy=Policy(require_contextual=False)).anonymize(
        load_text(source, "json"))
    data = json.loads(result.text)
    assert data["name"] == data["note"] == _token(result.text)
    assert data["account_number"].startswith("[[ID_")
    assert data["age"] == 42 and type(data["age"]) is int
    assert data["active"] is True
    assert list(data) == ["name", "age", "account_number", "active", "note"]
    assert result.report["checks"]["structured_roundtrip"] is True


def test_batch_propagates_explicit_field_identity_to_other_file():
    documents = [load_text('{"name":"Alice"}', "json"), load_text("Alice reviewed the draft.")]
    results = Anonymizer(detector=NoCandidates(), policy=Policy(require_contextual=False)).anonymize_many(documents)
    token = json.loads(results[0].text)["name"]
    assert token == _token(results[1].text)
    assert results[1].text == f"{token} reviewed the draft."


def test_outer_entity_wins_nested_candidate_but_crossing_spans_fail():
    source = "Alice Smith replied."
    nested = FixedCandidates([Entity(0, 11, "PERSON"), Entity(0, 5, "PERSON")])
    result = Anonymizer(detector=nested).anonymize_text(source)
    assert result.text == _token(result.text) + " replied."
    with pytest.raises(ValidationError, match="partially overlap"):
        resolve_entities(source, [Entity(0, 8, "PERSON"), Entity(6, 11, "PERSON")])


@pytest.mark.parametrize("candidate", [
    Entity(-1, 5, "PERSON"),
    Entity(0, 99, "PERSON"),
    Entity(True, 5, "PERSON"),
    Entity(0, 5, "person"),
    Entity(0, 5, "PERSON", score=float("nan")),
])
def test_invalid_detector_spans_fail_closed(candidate):
    with pytest.raises(ValidationError, match="invalid entity"):
        Anonymizer(detector=FixedCandidates([candidate])).anonymize_text("Alice replied.")


def test_report_contains_no_source_pii_or_field_hint():
    result = Anonymizer(detector=RegexDetector(), policy=Policy(require_contextual=False)).anonymize(
        load_text('{"Alice":"alice@example.test","amount":50}', "json"))
    serialized = json.dumps(result.report)
    assert "Alice" not in serialized
    assert "alice@example.test" not in serialized
    assert "amount" not in serialized
    assert result.report["entity_counts"]["EMAIL"] == 1


@pytest.mark.parametrize("cells", [
    "<th>Contacts</th><td>alex@<b>example</b>.test</td><td>lee@example.test</td><th>Paris</th>",
    "<th>Contacts<td>alex@<b>example</b>.test<td>lee@example.test<th>Paris",
])
def test_html_table_cells_keep_adjacent_emails_and_labels_separate(cells):
    document = load_text(f"<table><tr>{cells}</tr></table>", "html")
    result = Anonymizer(RegexDetector()).anonymize(document)
    assert result.report["entity_counts"]["EMAIL"] == 2
    label, first, second, city = result.text.splitlines()
    assert (label, city) == ("Contacts", "Paris")
    assert all(re.fullmatch(r"\[\[EMAIL_\d+_[0-9a-f]+\]\]", value) for value in (first, second))


@pytest.mark.parametrize("entries", [
    "<dt>Phones</dt><dd>416-555-0123</dd><dd>212-555-0123</dd>",
    "<dt>Phones<dd>416-555-0123<dd>212-555-0123",
])
def test_html_description_list_separates_adjacent_phone_numbers(entries):
    document = load_text(f"<dl>{entries}</dl>Paris", "html")
    result = Anonymizer(RegexDetector()).anonymize(document)
    assert result.report["entity_counts"] == {"PHONE": 2}
    label, first, second, city = result.text.splitlines()
    assert (label, city) == ("Phones", "Paris")
    assert first != second
    assert all(re.fullmatch(r"\[\[PHONE_\d+_[0-9a-f]+\]\]", value) for value in (first, second))


def test_html_contact_block_keeps_surrounding_text_out_of_email():
    document = load_text("Contact<address>alex@<strong>example</strong>.test</address>Paris", "html")
    result = Anonymizer(RegexDetector()).anonymize(document)
    assert re.fullmatch(r"Contact\n\[\[EMAIL_\d+_[0-9a-f]+\]\]\nParis\n", result.text)
    assert result.report["status"] == "review_required"


@pytest.mark.parametrize("suffix", [".", ". Next sentence.", '."', ".\n"])
def test_sentence_final_ipv4_is_redacted_without_consuming_punctuation(suffix):
    result = Anonymizer(RegexDetector()).anonymize_text("Host 192.0.2.42" + suffix)
    assert result.report["entity_counts"] == {"IP_ADDRESS": 1}
    assert re.fullmatch(r"Host \[\[IP_ADDRESS_\d+_[0-9a-f]+\]\]" + re.escape(suffix), result.text)


def test_url_redaction_preserves_markdown_wrapper_and_ipv6_sentence_boundary():
    text = "See [entry](https://example.test/wiki/A_(B)) and http://[2001:db8::1]."
    result = Anonymizer(RegexDetector()).anonymize_text(text)
    assert result.report["entity_counts"] == {"URL": 2}
    token = r"\[\[URL_\d+_[0-9a-f]+\]\]"
    assert re.fullmatch(rf"See \[entry\]\({token}\) and {token}\.", result.text)


def test_mixed_ipv6_is_fully_redacted_and_distinct_from_its_ipv4_tail():
    text = "Peer [2001:db8::192.0.2.42]:443, fallback 192.0.2.42."
    result = Anonymizer(RegexDetector()).anonymize_text(text)
    token = r"(\[\[IP_ADDRESS_\d+_[0-9a-f]+\]\])"
    match = re.fullmatch(rf"Peer \[{token}\]:443, fallback {token}\.", result.text)
    assert match and match[1] != match[2]


def test_apostrophe_email_is_fully_redacted_and_distinct_from_its_suffix():
    text = "To: sam.o'neil@example.test, neil@example.test. Copy 'sam.o'neil@example.test'."
    result = Anonymizer(RegexDetector()).anonymize_text(text)
    token = r"(\[\[EMAIL_\d+_[0-9a-f]+\]\])"
    match = re.fullmatch(rf"To: {token}, {token}\. Copy '\1'\.", result.text)
    assert match and match[1] != match[2]


def test_compact_phone_in_free_text_is_redacted_without_changing_numeric_reference():
    text = "Call +14165550182 ext. 123. Ref 4165550182."
    result = Anonymizer(RegexDetector()).anonymize_text(text)
    assert result.report["entity_counts"] == {"PHONE": 1}
    assert re.fullmatch(r"Call \[\[PHONE_\d+_[0-9a-f]+\]\]\. Ref 4165550182\.", result.text)


def test_regex_only_requires_review_when_contextual_detection_is_required():
    result = Anonymizer(detector=RegexDetector()).anonymize_text("Contact alice@example.test.")
    assert "alice@example.test" not in result.text
    assert result.report["status"] == "review_required"
    assert any("contextual" in reason for reason in result.report["review_reasons"])


def test_failing_utility_invariant_rejects_output():
    check = UtilityCheck("preserve-negation", lambda original, output: "not" not in output)
    with pytest.raises(ValidationError, match="utility invariant"):
        Anonymizer(detector=NoCandidates(), validators=[check]).anonymize_text("Do not release.")


def test_postscan_residual_candidate_requires_review():
    class ResidualDetector:
        name = "synthetic"
        contextual = True

        def __init__(self):
            self.calls = 0

        def detect(self, text):
            self.calls += 1
            if self.calls == 1:
                return [Entity(0, 5, "PERSON")]
            start = text.index("remnant")
            return [Entity(start, start + len("remnant"), "ID")]

    result = Anonymizer(detector=ResidualDetector()).anonymize_text("Alice and remnant")
    assert result.report["residual_candidates"] == 1
    assert result.report["status"] == "review_required"
    assert any("residual" in reason.lower() for reason in result.report["review_reasons"])
