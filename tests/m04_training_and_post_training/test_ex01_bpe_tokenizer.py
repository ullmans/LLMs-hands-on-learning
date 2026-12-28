from exercises.m04_training_and_post_training.ex01_bpe_tokenizer import ByteBPETokenizer


def test_bpe_train_encode_decode():
    corpus = (
        "low lower lowest newer wider low lower lowest "
        "banana bandana banana bandana שלום עולם שלום!"
    )
    tok = ByteBPETokenizer()
    tok.train(corpus, vocab_size=280)

    assert len(tok.vocab) == 280, f"Expected vocab size 280, got {len(tok.vocab)}"
    assert len(tok.merges) == 280 - 256

    for sample in ["low lower lowest", "banana bandana", "שלום עולם!", ""]:
        ids = tok.encode(sample)
        assert tok.decode(ids) == sample, f"Round-trip decode failed for {sample!r}"

    # Should compress repeated corpus significantly below raw UTF-8 byte length
    raw_len = len(corpus.encode("utf-8"))
    encoded_len = len(tok.encode(corpus))
    assert encoded_len < raw_len, f"BPE did not compress text: {encoded_len} >= {raw_len}"


def test_bpe_special_tokens():
    tok = ByteBPETokenizer()
    tok.train("hello world hello world", vocab_size=262)
    tok.register_special_tokens({"<|bos|>": 1000, "<|eos|>": 1001})

    s = "<|bos|>hello world<|eos|>"
    ids = tok.encode_with_special(s)
    assert ids[0] == 1000 and ids[-1] == 1001, f"Special tokens not preserved: {ids}"
    assert tok.decode(ids) == s
