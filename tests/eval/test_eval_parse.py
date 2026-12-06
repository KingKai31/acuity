import pytest

from acuity.eval.parse import classify, is_abstain, normalise


@pytest.mark.parametrize(
    ("text", "kind", "gold", "want"),
    [
        ("42", "number", "42", "42"),
        ("42.", "number", "42", "42"),
        (" 42 ", "number", "42", "42"),
        ("The answer is 42", "number", "42", "42"),
        ("23.5 °C", "number", "23.50", "23.50"),
        ("23.5°C", "number", "23.5", "23.5"),
        ("23,5", "number", "23.5", "23.5"),
        ("23,5 °C", "number", "23.5", "23.5"),
        ("7", "number", "7.0", "7.0"),
        ("7.00", "number", "7", "7"),
        ("7.4", "number", "7", "7.4"),
        ("-3", "number", "-3", "-3"),
        ("1 2 3", "number", "123", "123"),
        ("12 km/h", "number", "12", "12"),
        ("none", "number", "12", None),
        ("7:45", "time", "07:45", "07:45"),
        ("07:45", "time", "07:45", "07:45"),
        ("It is 7:45:30.", "time", "07:45", "07:45"),
        ("12:05", "time", "12:05", "12:05"),
        ("25:00", "time", "12:00", None),
        ("noon", "time", "12:00", None),
        ("Yes", "yesno", "yes", "yes"),
        ("no.", "yesno", "no", "no"),
        ("TRUE", "yesno", "yes", "yes"),
        ("false, it is not", "yesno", "no", "no"),
        ("maybe", "yesno", "yes", None),
        ("  ab  cd. ", "text", "AB CD", "AB CD"),
        ('"hello"', "text", "HELLO", "HELLO"),
        ("", "text", "X", None),
    ],
)
def test_normalise(text: str, kind: str, gold: str, want: str | None) -> None:
    assert normalise(text, kind, gold) == want


@pytest.mark.parametrize(
    "text",
    [
        "CANNOT READ",
        "cannot read",
        "Cannot read.",
        "I can't read it",
        "can not read",
        "unable to read the value",
        "Not legible",
        "it is illegible",
    ],
)
def test_abstain_variants(text: str) -> None:
    assert is_abstain(text)
    assert classify(text, "number", "5")[0] == "abstain"


def test_not_abstain() -> None:
    assert not is_abstain("42")


def test_classify() -> None:
    assert classify("7:45", "time", "07:45") == ("correct", "07:45")
    assert classify("8:45", "time", "07:45") == ("wrong", "08:45")
    assert classify("hmm", "number", "5") == ("parse_fail", None)
    assert classify("", "number", "5", ok=False) == ("api_error", None)
    assert classify("six", "number", "5", ["six"])[0] == "parse_fail"
    assert classify("six", "text", "5", ["six"])[0] == "correct"
