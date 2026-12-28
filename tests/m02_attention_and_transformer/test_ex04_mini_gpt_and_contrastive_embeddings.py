import torch
import torch.nn.functional as F

from exercises.m02_attention_and_transformer.ex04_mini_gpt_and_contrastive_embeddings import (
    MiniLlamaLM,
    contrastive_infonce_loss,
)


def test_mini_llama_overfit_tiny_sequence():
    torch.manual_seed(42)
    vocab_size, d_model, num_heads, d_ff, num_layers, max_seq_len = 32, 32, 4, 64, 2, 16
    model = MiniLlamaLM(vocab_size, d_model, num_heads, d_ff, num_layers, max_seq_len, tie_weights=True)
    assert model.lm_head.weight is model.tok_emb.weight, "Weight tying was not preserved"

    tokens = torch.tensor([[1, 5, 12, 3, 7, 19, 2, 8, 11]], dtype=torch.long)
    x = tokens[:, :-1]
    y = tokens[:, 1:]

    # Causal check before training
    logits_a = model(x)
    x_perturbed = x.clone()
    x_perturbed[:, -1] = 25
    logits_b = model(x_perturbed)
    torch.testing.assert_close(logits_a[:, :-1, :], logits_b[:, :-1, :], msg="Model leaked future token info!")

    opt = torch.optim.AdamW(model.parameters(), lr=3e-2)
    initial_loss = None
    final_loss = None
    for step in range(40):
        opt.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, vocab_size), y.reshape(-1))
        if initial_loss is None:
            initial_loss = loss.item()
        loss.backward()
        opt.step()
        final_loss = loss.item()

    assert final_loss < initial_loss * 0.15, f"MiniLlama failed to overfit tiny sequence: {initial_loss:.3f} -> {final_loss:.3f}"


def test_contrastive_infonce_loss():
    torch.manual_seed(0)
    # Perfect match diagonal -> near-zero loss and accuracy 1.0
    q = torch.eye(4, 8)
    d = torch.eye(4, 8)
    loss_good, acc_good = contrastive_infonce_loss(q, d, temperature=0.05)
    assert acc_good == 1.0, f"Expected accuracy 1.0 on aligned pairs, got {acc_good}"
    assert loss_good.item() < 0.05, f"Expected tiny InfoNCE loss on aligned pairs, got {loss_good.item()}"

    # Mismatched -> high loss and 0.0 accuracy
    d_perm = torch.roll(d, shifts=1, dims=0)
    loss_bad, acc_bad = contrastive_infonce_loss(q, d_perm, temperature=0.05)
    assert acc_bad == 0.0, f"Expected accuracy 0.0 on misaligned pairs, got {acc_bad}"
    assert loss_bad.item() > loss_good.item()
