import keyword
import unicodedata

import pytest

from atomic_agentic.utils.core import validate_name

# Every sample passes str.isidentifier() before and after NFKC.
TELUGU = "క్లయింట్"
HINDI = "नमस्ते"
CYRILLIC = "имя"
CJK = "名前"
NAIVE = "naïve"
ANGSTROM = "ångström"
# Telugu consonant plus a decomposed vowel sign; NFKC composes it (3 -> 2 code points).
TELUGU_DECOMPOSED = "కై"

ASCII_VALID = ["hub", "_hub", "Hub_2", "a1_b2", "_", "__", "x", "match", "case", "type"]
UNICODE_VALID = [TELUGU, HINDI, CYRILLIC, CJK, NAIVE, ANGSTROM]


class TestValid:
    @pytest.mark.parametrize("name", ASCII_VALID)
    def test_ascii_and_soft_keywords_are_returned_unchanged(self, name):
        assert validate_name(name) == name

    @pytest.mark.parametrize("name", UNICODE_VALID)
    def test_multi_script_names_are_returned_unchanged(self, name):
        assert name.isidentifier()
        assert validate_name(name) == name

    @pytest.mark.parametrize("name", ASCII_VALID + UNICODE_VALID)
    def test_returns_a_str_equal_to_input_when_already_nfkc(self, name):
        result = validate_name(name)
        assert isinstance(result, str)
        assert result == name


class TestNfkc:
    def test_fullwidth_latin_is_normalized(self):
        assert validate_name("ｈｕｂ") == "hub"

    def test_ligature_is_normalized(self):
        assert validate_name("ﬁle") == "file"

    def test_decomposed_equals_composed(self):
        composed = "é"
        assert validate_name("é") == "é"
        assert composed.isidentifier()
        assert validate_name(composed) == "é"

    def test_telugu_decomposed_vowel_sign_is_composed(self):
        result = validate_name(TELUGU_DECOMPOSED)
        assert result == unicodedata.normalize("NFKC", TELUGU_DECOMPOSED)
        assert len(result) <= len(TELUGU_DECOMPOSED)
        assert len(result) < len(TELUGU_DECOMPOSED)

    def test_normalization_never_transliterates(self):
        assert validate_name(CYRILLIC) == CYRILLIC

    @pytest.mark.parametrize(
        "name",
        ASCII_VALID + UNICODE_VALID + ["ｈｕｂ", "ﬁle", TELUGU_DECOMPOSED],
    )
    def test_result_is_a_valid_identifier(self, name):
        assert validate_name(name).isidentifier()


class TestRejected:
    @pytest.mark.parametrize("value", [1, None, b"hub", ["hub"], object(), 1.5])
    def test_non_str_raises_type_error(self, value):
        with pytest.raises(TypeError, match="name must be a string; got"):
            validate_name(value)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "value",
        [
            "",
            " ",
            " hub",
            "hub ",
            "hub\n",
            "1hub",
            "a-b",
            "a b",
            "a.b",
            "hub!",
            "ｈ ｕ",
        ],
    )
    def test_not_an_identifier_raises_value_error(self, value):
        with pytest.raises(ValueError, match="valid Python identifier"):
            validate_name(value)

    @pytest.mark.parametrize("value", keyword.kwlist)
    def test_keyword_raises_value_error(self, value):
        with pytest.raises(ValueError, match="must not be a Python keyword"):
            validate_name(value)

    def test_debug_is_rejected(self):
        with pytest.raises(ValueError, match="must not be a Python keyword"):
            validate_name("__debug__")

    def test_fullwidth_keyword_is_rejected_after_normalization(self):
        with pytest.raises(ValueError, match="must not be a Python keyword"):
            validate_name("ｃｌａｓｓ")

    def test_only_type_and_value_errors(self):
        bad = [1, None, b"x", "", " hub", "1a", "a-b", "class", "None", "__debug__",
               "ｃｌａｓｓ", "\ud800", "a\x00b"]
        for value in bad:
            with pytest.raises((TypeError, ValueError)) as info:
                validate_name(value)  # type: ignore[arg-type]
            assert type(info.value) in {TypeError, ValueError}


class TestLabel:
    @pytest.mark.parametrize("value", [5, "", "class"])
    def test_what_appears_in_every_message(self, value):
        with pytest.raises((TypeError, ValueError)) as info:
            validate_name(value, "parameter name")  # type: ignore[arg-type]
        assert str(info.value).startswith("parameter name must")

    def test_default_label_is_name(self):
        for value in (5, "", "class"):
            with pytest.raises((TypeError, ValueError)) as info:
                validate_name(value)  # type: ignore[arg-type]
            assert str(info.value).startswith("name must")

    def test_message_shows_the_original_value(self):
        with pytest.raises(ValueError) as info:
            validate_name("a-b")
        assert repr("a-b") in str(info.value)
        with pytest.raises(ValueError) as info:
            validate_name("ｃｌａｓｓ")
        assert repr("ｃｌａｓｓ") in str(info.value)


class TestNormalizeNameKey:
    def test_composes_the_decomposed_spelling(self):
        from atomic_agentic.utils.core import normalize_name_key

        assert normalize_name_key(TELUGU_DECOMPOSED) == unicodedata.normalize("NFKC", TELUGU_DECOMPOSED)
        assert len(normalize_name_key(TELUGU_DECOMPOSED)) == 2

    def test_does_not_validate_or_strip(self):
        from atomic_agentic.utils.core import normalize_name_key

        assert normalize_name_key(" not an identifier! ") == " not an identifier! "
        assert normalize_name_key("class") == "class"

    def test_is_exported(self):
        from atomic_agentic.utils import core

        assert "normalize_name_key" in core.__all__


class TestDeletedPatterns:
    def test_regex_name_patterns_are_gone(self):
        from atomic_agentic.constants import agents, core

        assert not hasattr(core, "IDENTIFIER_PATTERN")
        assert not hasattr(core, "IDENTIFIER_PATTERN_TEXT")
        assert not hasattr(agents, "CONVERSATION_NAME_PATTERN")
