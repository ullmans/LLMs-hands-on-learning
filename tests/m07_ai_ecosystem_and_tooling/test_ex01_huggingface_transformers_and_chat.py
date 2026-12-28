import torch

from exercises.m07_ai_ecosystem_and_tooling.ex01_huggingface_transformers_and_chat import (
    apply_hf_chat_template_and_mask,
    build_hf_fast_tokenizer,
    build_tiny_hf_llama,
    hf_incremental_generate_greedy,
    prepare_left_padded_gen_batch,
    prepare_right_padded_sft_batch,
)


def test_hf_tokenizer_and_chat_template_masking():
    tok = build_hf_fast_tokenizer(["system", "user", "assistant", "Be", "brief", "Hi", "Hello", "world"])
    msgs = [
        {"role": "system", "content": "Be brief"},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello world"},
    ]
    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    assert "<|im_start|>assistant" in rendered and "<|im_end|>" in rendered

    ids, labels = apply_hf_chat_template_and_mask(tok, msgs)
    assert len(ids) == len(labels) and len(ids) > 0
    unmasked_tokens = [tok.decode([tid]) for tid in labels if tid != -100]
    unmasked_text = " ".join(unmasked_tokens)
    assert "Hello" in unmasked_text and "world" in unmasked_text
    assert "Be" not in unmasked_text and "Hi" not in unmasked_text, (
        f"System/user tokens leaked into SFT training labels: {unmasked_text!r}"
    )


def test_tiny_hf_llama_and_incremental_generate():
    torch.manual_seed(0)
    model = build_tiny_hf_llama(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model.eval()
    assert model.config.num_key_value_heads == 2

    prompt = torch.tensor([[1, 5, 9, 12]], dtype=torch.long)
    out_cached = hf_incremental_generate_greedy(model, prompt, max_new_tokens=5)
    assert out_cached.shape == (1, 9), f"Expected generated shape (1, 9), got {out_cached.shape}"

    seq = prompt.clone()
    with torch.no_grad():
        for _ in range(5):
            logits = model(input_ids=seq, use_cache=False).logits
            nxt = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            seq = torch.cat([seq, nxt], dim=-1)

    torch.testing.assert_close(
        out_cached,
        seq,
        msg="Incremental KV-cached generation diverged from full non-cached greedy generation!",
    )


def test_left_vs_right_padding():
    pad_id = 0
    seqs = [[3, 4], [7, 8, 9, 10]]

    inp_r, mask_r, labels_r = prepare_right_padded_sft_batch(seqs, pad_id)
    assert inp_r.shape == (2, 4)
    assert torch.equal(inp_r[0], torch.tensor([3, 4, 0, 0]))
    assert torch.equal(mask_r[0], torch.tensor([1, 1, 0, 0]))
    assert torch.equal(labels_r[0], torch.tensor([3, 4, -100, -100]))

    inp_l, mask_l, pos_l = prepare_left_padded_gen_batch(seqs, pad_id)
    assert torch.equal(inp_l[0], torch.tensor([0, 0, 3, 4]))
    assert torch.equal(mask_l[0], torch.tensor([0, 0, 1, 1]))
    assert torch.equal(pos_l[0, 2:], torch.tensor([0, 1])), "Real tokens after left pad must start at position 0!"

    torch.manual_seed(1)
    model = build_tiny_hf_llama(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1)
    model.eval()
    with torch.no_grad():
        unpadded_logits = model(input_ids=torch.tensor([[3, 4]])).logits
        batched_logits = model(input_ids=inp_l, attention_mask=mask_l, position_ids=pos_l).logits
    torch.testing.assert_close(
        batched_logits[0, 2:, :],
        unpadded_logits[0],
        atol=1e-5,
        rtol=1e-5,
        msg="Left-padded batch logits did not match unpadded logits (check position_ids & attention_mask!)",
    )
