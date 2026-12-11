"""cpfn.models.gpt2 on CPU."""

import torch

from cpfn.models.gpt2 import TransformerModel, build_model, count_params

D = 5


def _model(n_layer=2, n_embd=32, n_head=2, pos_encode=False):
    torch.manual_seed(0)
    return TransformerModel(D + 1, 21, n_embd=n_embd, n_layer=n_layer, n_head=n_head,
                            pos_encode=pos_encode)  # fmt: skip


def test_cpu_forward():
    model = _model().eval()
    xs, ys = torch.randn(3, 20, D + 1), torch.randn(3, 20)
    pred, hidden = model(xs, ys, output_hidden_states=True)
    assert pred.shape == (3, 20) and pred.dtype == torch.float32
    assert len(hidden) == 2 + 1 and all(h.shape == (3, 40, 32) for h in hidden)
    assert torch.equal(model(xs, ys), pred)
    assert model(xs, ys, inds=[0, 5]).shape == (3, 2)


def test_pos_encode_off_adds_no_position_embedding():
    model = _model().eval()
    wpe = model._backbone.wpe.weight
    assert not wpe.requires_grad and torch.count_nonzero(wpe) == 0
    xs, ys = torch.randn(2, 6, D + 1), torch.randn(2, 6)
    embeddings = model(xs, ys, output_hidden_states=True)[1][0]
    assert torch.equal(embeddings, model._read_in(model._combine(xs, ys)))
    on = _model(pos_encode=True)._backbone.wpe.weight
    assert on.requires_grad and torch.count_nonzero(on) > 0


def test_param_count(record_property):
    e, L = 64, 2
    model = build_model({"n_layer": L, "n_embd": e, "n_head": 2}, n_dims=D + 1, n_positions=101)
    expected = (D + 1) * e + e + L * (12 * e * e + 13 * e) + 2 * e + e + 1
    assert count_params(model) == expected
    record_property("n_params_smoke", expected)
