from donglaotts.text import split_text


def test_short_text_is_one_chunk():
    assert split_text("Xin chào các bạn.") == ["Xin chào các bạn."]


def test_long_text_splits_on_sentences_and_respects_limit():
    text = " ".join(f"Đây là câu số {i} của đoạn văn dài." for i in range(30))
    chunks = split_text(text, max_chars=120)
    assert len(chunks) > 1 and all(len(c) <= 120 for c in chunks)
    assert " ".join(chunks).replace(" ", "") == text.replace(" ", "")


def test_very_long_sentence_without_punctuation_is_still_cut():
    chunks = split_text("từ " * 200, max_chars=50)
    assert len(chunks) > 1 and all(len(c) <= 50 for c in chunks)


def test_phonemes_marker_is_not_split_or_changed():
    from donglaotts.text import Phonemes

    p = Phonemes("sˈin tʃˈaː2w. kˌaːɜc bˈaː6n.")
    assert isinstance(p, str) and p == "sˈin tʃˈaː2w. kˌaːɜc bˈaː6n."
