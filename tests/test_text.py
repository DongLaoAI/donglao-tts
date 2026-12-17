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


def test_one_chunk_per_sentence_with_pause_by_punctuation():
    from donglaotts.text import PAUSE_MS, pause_after, split_chunks

    text = "Xin chào các bạn. Tôi là trợ lý ảo. Hôm nay trời đẹp lắm!\nBuổi chiều chúng ta đi dạo quanh hồ nhé."
    assert split_chunks(text) == [
        ("Xin chào các bạn.", "sentence"),
        ("Tôi là trợ lý ảo.", "sentence"),
        ("Hôm nay trời đẹp lắm!", "paragraph"),
        ("Buổi chiều chúng ta đi dạo quanh hồ nhé.", "paragraph"),
    ]
    assert PAUSE_MS["paragraph"] > PAUSE_MS["sentence"] > PAUSE_MS["clause"] > PAUSE_MS["word"] > 0
    assert pause_after("sentence") == PAUSE_MS["sentence"] and pause_after("sentence", 0) == 0.0


def test_long_sentence_is_cut_on_commas_and_pauses_shorter():
    from donglaotts.text import split_chunks

    s = "Một mệnh đề khá dài để thử " + ", ".join(f"mệnh đề số {i} nói về chuyện hàng ngày" for i in range(8)) + "."
    ch = split_chunks(s, max_chars=100)
    assert len(ch) > 1 and all(len(c) <= 100 for c, _ in ch)
    assert [b for _, b in ch[:-1]] == ["clause"] * (len(ch) - 1) and ch[-1][1] == "paragraph"


def test_very_short_sentence_joins_the_next():
    from donglaotts.text import split_chunks

    assert split_chunks("Vâng. Tôi hiểu rồi, cảm ơn bạn nhiều.") == [
        ("Vâng. Tôi hiểu rồi, cảm ơn bạn nhiều.", "paragraph")
    ]
