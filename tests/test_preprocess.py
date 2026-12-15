import pytest

from src.preprocess import MAX_CHARS, clean_text, extract_urls, html_to_text


# --- html_to_text -------------------------------------------------------------------------------

def test_html_to_text_leaves_plain_text_untouched():
    text = "if a < b and b > c then a < c"
    assert html_to_text(text) is text


def test_html_to_text_strips_tags():
    assert html_to_text("<p>Hello <b>world</b></p>").split() == ["Hello", "world"]


@pytest.mark.parametrize("hidden", [
    "<script type='text/javascript'>alert('x')</script>",
    "<style>.x { color: red }</style>",
    "<head><title>t</title></head>",
    "<!-- alert('x') -->",
])
def test_html_to_text_drops_script_style_head_and_comments(hidden):
    out = html_to_text(f"<html><body>visible{hidden}</body></html>")
    assert out.split() == ["visible"]


def test_html_to_text_decodes_entities():
    out = html_to_text("<p>&amp;&lt;&gt;&quot;&#65;&#x42;&nbsp;&mdash;</p>")
    assert out.strip() == '&<>"AB -'


@pytest.mark.parametrize("entity", ["&#0;", "&#xD800;", "&#x110000;"])
def test_html_to_text_replaces_invalid_code_points_with_space(entity):
    assert html_to_text(f"<p>a{entity}b</p>").strip() == "a b"


def test_html_to_text_keeps_unknown_named_entities():
    assert html_to_text("<p>&bogus;</p>").strip() == "&bogus;"


# --- clean_text ---------------------------------------------------------------------------------

@pytest.mark.parametrize("missing", [None, float("nan"), 3])
def test_clean_text_treats_non_strings_as_empty(missing):
    assert clean_text(missing, "Hello") == "hello"
    assert clean_text("Hello", missing) == "hello"
    assert clean_text(missing, missing) == ""


def test_clean_text_lowercases_and_joins_subject_and_body():
    assert clean_text("URGENT Notice", "Verify Your Account") == "urgent notice verify your account"


def test_clean_text_removes_html_but_keeps_link_text():
    body = "<html><body><p>Click <a href='http://evil.example/login'>here</a></p></body></html>"
    assert clean_text("", body) == "click here"


@pytest.mark.parametrize("url", [
    "http://example.com/login?id=1",
    "https://secure.example.com",
    "www.example.com/path",
    "http : / / www . example . com / login",  # Enron / Ling-Spam pre-tokenized style
])
def test_clean_text_replaces_urls(url):
    assert clean_text("", f"visit {url} now") == "visit <url> now"


@pytest.mark.parametrize("address", ["john.doe@example.com", "john.doe @ example . com"])
def test_clean_text_replaces_email_addresses(address):
    assert clean_text("", f"write to {address} today") == "write to <email> today"


def test_clean_text_maps_digits_to_zero():
    assert clean_text("", "pay 1500 usd by 12/31") == "pay 0 usd by 0 / 0"


def test_clean_text_collapses_repeated_punctuation_but_not_words():
    assert clean_text("", "now !!!!! ----- yes yes") == "now ! - yes yes"


def test_clean_text_collapses_repeated_placeholders():
    assert clean_text("", "http://a.com http://b.com") == "<url>"


def test_clean_text_removes_list_tags_from_subject():
    assert clean_text("[ILUG] meeting", "") == "meeting"


def test_clean_text_removes_mime_encoded_words():
    assert clean_text("=?utf-8?B?SGVsbG8=?= offer", "") == "offer"


def test_clean_text_removes_reply_quote_marks():
    assert clean_text("", "> > quoted\n> also quoted\nreply") == "quoted also quoted reply"


@pytest.mark.parametrize("contraction", ["don't", "do n't", "don’t", "don ' t"])
def test_clean_text_unifies_contraction_styles(contraction):
    assert clean_text("", f"I {contraction} know") == "i don't know"


def test_clean_text_drops_possessive_s():
    assert clean_text("", "the company's plan") == "the company plan"


def test_clean_text_masks_corpus_specific_names():
    # Names from configs/data.yaml (mask_terms) would let a model recognise the source corpus.
    assert clean_text("", "Hi Jose, see monkey.org and the enron plan") == \
        "hi <name> , see <name> and the <name> plan"


def test_clean_text_masks_whole_words_only():
    assert clean_text("", "monkeys") == "monkeys"


def test_clean_text_replaces_replacement_character():
    assert clean_text("", "caf�e") == "caf e"


def test_clean_text_truncates_long_input():
    out = clean_text("", "a" * (MAX_CHARS + 5000))
    assert out == "a" * (MAX_CHARS - 1)  # the "\n" between subject and body counts toward the limit


def test_clean_text_formats_of_different_corpora_converge():
    raw = clean_text("Account update", "Please visit http://example.com/verify. Don't wait!")
    pretokenized = clean_text("account update",
                              "please visit http : / / example . com / verify . do n't wait !")
    assert raw == pretokenized


def test_clean_text_is_idempotent():
    once = clean_text("Re: [ILUG] Offer", "<p>Pay $1500 at http://x.com or mail a@b.com !!!</p>")
    assert clean_text("", once) == once


# --- extract_urls -------------------------------------------------------------------------------

def test_extract_urls_finds_urls_in_subject_and_body():
    urls = extract_urls("see www.example.com", "go to https://a.example/c?d=1 now")
    assert urls == ["www.example.com", "https://a.example/c?d=1"]


def test_extract_urls_rejoins_pretokenized_urls():
    assert extract_urls("", "http : / / bad . example / p") == ["http://bad.example/p"]


@pytest.mark.parametrize("subject, body", [(None, None), ("", ""), ("hello", "no links here")])
def test_extract_urls_returns_empty_list_without_urls(subject, body):
    assert extract_urls(subject, body) == []
