"""Behavior checks for local candidate detection and exact text offsets."""

import importlib.util

import pytest

from contextveil.detectors import CompositeDetector, GlossaryDetector, RegexDetector, SpacyDetector
from contextveil.models import ContextVeilError


def test_regex_detects_structured_values_and_validates_checksums():
    text = (
        "Write to a@example.org; call (416) 555-0182. "
        "SSN 123-45-6789; card 4111 1111 1111 1111. "
        "Host 192.0.2.4 or 2001:db8::1. See https://example.org/page. "
        "Ignore 4111 1111 1111 1112, 999.1.1.1, and 000-12-3456."
    )
    found = RegexDetector().detect(text)
    values = {(entity.label, text[entity.start : entity.end]) for entity in found}
    assert values == {
        ("EMAIL", "a@example.org"),
        ("PHONE", "(416) 555-0182"),
        ("SSN", "123-45-6789"),
        ("CREDIT_CARD", "4111 1111 1111 1111"),
        ("IP_ADDRESS", "192.0.2.4"),
        ("IP_ADDRESS", "2001:db8::1"),
        ("URL", "https://example.org/page"),
    }


@pytest.mark.parametrize("address", [
    "sam.o'neil@example.test",
    "d'arcy+notes@example.test",
    "a'b'c@example.test",
    "plain@example.test",
])
def test_email_offsets_include_internal_apostrophes_but_not_surrounding_quotes(address):
    text = f"📨 Don't forget '{address}'."
    found = RegexDetector().detect(text)
    assert [(e.label, text[e.start:e.end]) for e in found] == [("EMAIL", address)]


def test_email_quote_after_non_ascii_text_is_a_boundary():
    text = "邮箱'alex@example.test'"
    assert [text[e.start:e.end] for e in RegexDetector().detect(text)] == ["alex@example.test"]


@pytest.mark.parametrize("address", [
    "::ffff:192.0.2.42",
    "2001:db8::192.0.2.42",
    "2001:db8:1:2:3:4:192.0.2.42",
])
def test_mixed_ipv6_is_one_complete_span(address):
    text = f"📡 主机 [{address}]:443"
    found = RegexDetector().detect(text)
    assert [(e.label, text[e.start:e.end]) for e in found] == [("IP_ADDRESS", address)]


def test_invalid_ipv6_does_not_suppress_a_valid_ipv4_after_a_colon():
    text = "Invalid ::ffff:192.0.2.999 and ::ffff:192.0.2.42.example. Peer abc:1:192.0.2.7."
    found = RegexDetector().detect(text)
    assert [(e.label, text[e.start:e.end]) for e in found] == [("IP_ADDRESS", "192.0.2.7")]


@pytest.mark.parametrize("url, suffix", [
    ("https://example.test/wiki/A_(B_(C))", ")."),
    ("https://example.test/?ids=[1,2]", "];"),
    ("https://example.test/{item}", "}!"),
    ("http://[2001:db8::1]", "."),
    ("https://example.test/a(b)c", ")]}"),
    ("https://example.test/%28", "),"),
    ("https://example.test/plain", "?!"),
])
def test_url_offsets_keep_paired_brackets_and_exclude_prose(url, suffix):
    prefix = "🔗 参见 "
    found = RegexDetector().detect(prefix + url + suffix)
    assert [(e.start, e.end) for e in found if e.label == "URL"] == [(len(prefix), len(prefix + url))]


def test_ipv4_detector_skips_longer_dotted_tokens_and_invalid_octets():
    text = "Build 1.2.3.4.5. Hosts 192.0.2.42.example and node.192.0.2.42. Invalid 192.0.2.256."
    assert not any(entity.label == "IP_ADDRESS" for entity in RegexDetector().detect(text))


def test_regex_requires_context_for_ids_and_secrets_and_preserves_utility_numbers():
    text = "Usage 123456 kWh, price $123.45 on 2026-10-22; Account ID: AB-1234; API key = sk-abcdefgh1234."
    found = RegexDetector().detect(text)
    assert [(entity.label, text[entity.start : entity.end]) for entity in found] == [
        ("ID", "AB-1234"),
        ("SECRET", "sk-abcdefgh1234"),
    ]


def test_compact_nanp_phone_spans_include_country_code_and_extensions():
    text = "☎ Montréal: +15145550123, backup +14165550182x42 or +12125550199 ext. 7."
    found = [entity for entity in RegexDetector().detect(text) if entity.label == "PHONE"]
    assert [text[entity.start:entity.end] for entity in found] == [
        "+15145550123", "+14165550182x42", "+12125550199 ext. 7",
    ]


def test_compact_nanp_phone_requires_prefix_valid_digit_groups_and_boundaries():
    text = (
        "IDs 4165550182 14165550182, timestamp 1766649600, expression n+14165550182. "
        "Invalid +10165550182, +14161550182, +1416555018, +141655501829, +14165550182abc."
    )
    assert not any(entity.label == "PHONE" for entity in RegexDetector().detect(text))


def test_phone_extension_is_included_in_the_same_redaction_span():
    text = "Call 416-555-0182 ext. 123; backup +1 647-555-0199x42."
    found = [entity for entity in RegexDetector().detect(text) if entity.label == "PHONE"]
    assert [text[entity.start : entity.end] for entity in found] == [
        "416-555-0182 ext. 123",
        "+1 647-555-0199x42",
    ]


def test_glossary_unicode_offsets_repeats_and_explicit_alias_linkage():
    text = "🌿 Montréal met MTL. Montréalais stayed; MTL returned."
    detector = GlossaryDetector(
        [
            {"value": "Montréal", "label": "LOCATION", "canonical": "Montréal"},
            {"value": "MTL", "label": "LOCATION", "canonical": "Montréal"},
        ]
    )
    found = detector.detect(text)
    assert [text[entity.start : entity.end] for entity in found] == ["Montréal", "MTL", "MTL"]
    assert {entity.canonical for entity in found} == {"Montréal"}
    assert found[0].start == 2  # Python Unicode codepoint offset after the emoji and space.


def test_glossary_handles_punctuation_and_rejects_invalid_entries_without_echoing_them():
    assert ["C++", "C++"] == [
        "C++ toolkit C++"[entity.start : entity.end]
        for entity in GlossaryDetector([{"value": "C++", "label": "ORG"}]).detect("C++ toolkit C++")
    ]
    with pytest.raises(ContextVeilError, match="nonempty string") as error:
        GlossaryDetector([{"value": "private data", "label": ""}])
    assert "private data" not in str(error.value)


@pytest.mark.parametrize("entries", [None, "private", ["private"], [{"value": "private", "label": "lowercase"}]])
def test_glossary_malformed_configuration_has_safe_errors(entries):
    with pytest.raises(ContextVeilError) as error:
        GlossaryDetector(entries)
    assert "private" not in str(error.value)


def test_glossary_rejects_conflicts_and_bounds_config():
    base = {"value": "Acme", "label": "ORG", "canonical": "Acme Corp"}
    for conflicting in (
        {"value": "ACME", "label": "PERSON", "canonical": "Acme Corp"},
        {"value": "acme", "label": "ORG", "canonical": "Other Corp"},
    ):
        with pytest.raises(ContextVeilError, match="conflicting"):
            GlossaryDetector([base, conflicting])
    assert len(GlossaryDetector([base, base]).detect("Acme")) == 1
    with pytest.raises(ContextVeilError, match="too many"):
        GlossaryDetector([base] * 1001)
    with pytest.raises(ContextVeilError, match="too long"):
        GlossaryDetector([{"value": "a" * 257, "label": "ORG"}])


def test_composite_accumulates_candidates_including_duplicates():
    child = GlossaryDetector([{"value": "Acme", "label": "ORG"}])
    combined = CompositeDetector([child, child])
    assert combined.contextual is False
    assert len(combined.detect("Acme")) == 2


def test_spacy_missing_model_is_actionable_and_safe():
    if importlib.util.find_spec("spacy") is None:
        with pytest.raises(ContextVeilError, match="Install spaCy"):
            SpacyDetector()
    else:
        with pytest.raises(ContextVeilError, match="Install the requested spaCy model") as error:
            SpacyDetector("model_that_is_not_installed")
        assert "model_that_is_not_installed" not in str(error.value)


def test_spacy_requires_ner_and_reports_processing_errors_without_input(monkeypatch):
    spacy = pytest.importorskip("spacy")
    monkeypatch.setattr(spacy.util, "is_package", lambda model: True)
    monkeypatch.setattr(spacy, "load", lambda model: spacy.blank("en"))
    with pytest.raises(ContextVeilError, match="enabled NER"):
        SpacyDetector()

    class BrokenNlp:
        max_length = 100

        def __call__(self, text):
            raise ValueError("private input")

    detector = SpacyDetector.__new__(SpacyDetector)
    detector._nlp = BrokenNlp()
    with pytest.raises(ContextVeilError, match="maximum document length") as length_error:
        detector.detect("private input" * 20)
    assert "private input" not in str(length_error.value)
    with pytest.raises(ContextVeilError, match="could not process") as processing_error:
        detector.detect("private input")
    assert "private input" not in str(processing_error.value)


def test_spacy_installed_model_smoke():
    spacy = pytest.importorskip("spacy")
    if not spacy.util.is_package("en_core_web_sm"):
        pytest.skip("en_core_web_sm is not installed")
    detector = SpacyDetector()
    text = "Ada Lovelace visited London on 10 October 1843."
    found = detector.detect(text)
    assert detector.contextual is True
    assert {(entity.label, text[entity.start : entity.end]) for entity in found} >= {
        ("PERSON", "Ada Lovelace"),
        ("LOCATION", "London"),
    }
    assert all(text[entity.start : entity.end] for entity in found)
    assert all(entity.label in {"PERSON", "ORG", "LOCATION"} for entity in found)
    assert not any(entity.label in {"DATE", "MONEY", "QUANTITY"} for entity in found)
