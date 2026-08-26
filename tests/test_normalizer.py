from Evals.normalizer import (basic_normalizer, english_normalizer,
                                 get_normalizer, identity_normalizer)


def test_basic_strips_punctuation_and_case():
    assert basic_normalizer("Hello, World!") == "hello world"


def test_basic_removes_bracketed_annotations():
    assert basic_normalizer("hello [laughter] world (noise)") == "hello world"


def test_contractions_expand_consistently():
    assert english_normalizer("don't") == english_normalizer("do not")
    assert english_normalizer("I'll go") == english_normalizer("i will go")
    assert english_normalizer("can't") == "can not"


def test_abbreviations():
    assert english_normalizer("Mr. Smith") == "mister smith"
    assert english_normalizer("Dr. Who") == "doctor who"


def test_fillers_dropped():
    assert english_normalizer("um so uh yes") == "so yes"


def test_british_american_unified():
    assert english_normalizer("colour centre") == english_normalizer("color center")


def test_spelled_numbers_match_digits():
    assert english_normalizer("twenty three") == english_normalizer("23")
    assert english_normalizer("two hundred and five") == "205"
    assert english_normalizer("first") != ""          # ordinals stay words
    assert english_normalizer("1st place") == "1 place"


def test_ambiguous_year_is_not_summed():
    # "nineteen ninety" must not become 109
    assert english_normalizer("nineteen ninety") == "19 90"


def test_identity_only_collapses_whitespace():
    assert identity_normalizer("  Hello,   World! ") == "Hello, World!"


def test_registry():
    assert get_normalizer("english")("Hello!") == "hello"
    try:
        get_normalizer("nope")
    except ValueError as e:
        assert "unknown normalizer" in str(e)
    else:
        raise AssertionError("expected ValueError")
