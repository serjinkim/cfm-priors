# Ported from icl-bayesian-prism/src/models.py@3134708 (MIT). Changes: TransformerModel only, built from a config dict; pos_encode defaults to off and zeroes and freezes GPT-2's position table instead of copying GPT2Model.forward; the unused token table has one frozen row; x-tokens are [x, t].
#
# MIT License
#
# Copyright (c) 2024 Madhur Panwar, Kabir Ahuja, Navin Goyal
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# icl-bayesian-prism derives from in-context-learning (Garg et al., MIT); its notice:
#
# MIT License
#
# Copyright (c) 2022 Dimitris Tsipras, Shivam Garg
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""GPT-2 in-context model, the default backbone (Garg et al., Panwar et al.).

The sequence interleaves x-tokens [x, t] and y-tokens [y, 0, ..., 0], both through one
linear read-in; a linear read-out predicts the outcome at every x-token. The causal mask
makes the prediction at x-token i a function of the first i - 1 pairs and x_i only.

Panwar's pos_encode=False used a copy of GPT2Model.forward (transformers 4.17) with the
position embedding removed. That copy does not run on current transformers; a zero,
frozen position table gives the same hidden states (inputs_embeds + 0). The token table
wte is never used (inputs come as embeddings), so it has one row instead of GPT-2's 50257,
which would add 50257 * n_embd unused parameters, and it is frozen.
"""

import torch
from torch import nn
from transformers import GPT2Config, GPT2Model


class TransformerModel(nn.Module):
    def __init__(
        self,
        n_dims,
        n_positions,
        n_embd=128,
        n_layer=12,
        n_head=4,
        pos_encode=False,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
        use_cache=False,
    ):
        super().__init__()
        configuration = GPT2Config(
            vocab_size=1,
            bos_token_id=None,  # no token ids are used; GPT-2's 50256 would exceed vocab_size
            eos_token_id=None,
            n_positions=2 * n_positions,
            n_embd=n_embd,
            n_layer=n_layer,
            n_head=n_head,
            resid_pdrop=resid_pdrop,
            embd_pdrop=embd_pdrop,
            attn_pdrop=attn_pdrop,
            use_cache=use_cache,
        )
        self.name = f"gpt2_embd={n_embd}_layer={n_layer}_head={n_head}_pos_encode{pos_encode}"

        self.n_positions = n_positions
        self.n_dims = n_dims
        self.pos_encode = pos_encode
        self._read_in = nn.Linear(n_dims, n_embd)
        self._backbone = GPT2Model(configuration)
        self._backbone.wte.weight.requires_grad_(False)
        if not pos_encode:
            nn.init.zeros_(self._backbone.wpe.weight)
            self._backbone.wpe.weight.requires_grad_(False)
        self._read_out = nn.Linear(n_embd, 1)

    @staticmethod
    def _combine(xs_b, ys_b):
        """Interleaves the x's and the y's into a single sequence."""
        bsize, points, dim = xs_b.shape
        ys_b_wide = torch.cat(
            (
                ys_b.view(bsize, points, 1),
                torch.zeros(bsize, points, dim - 1, device=ys_b.device, dtype=ys_b.dtype),
            ),
            axis=2,
        )
        zs = torch.stack((xs_b, ys_b_wide), dim=2)
        zs = zs.view(bsize, 2 * points, dim)
        return zs

    def forward(self, xs, ys, inds=None, output_hidden_states=False):
        """Predictions at the x-tokens, shape (batch, points), or at `inds` only.

        With output_hidden_states, also the n_layer + 1 hidden states of GPT-2 (the
        embeddings first; the last one is after the final layer norm), each of shape
        (batch, 2 * points, n_embd).
        """
        if inds is None:
            inds = torch.arange(ys.shape[1])
        else:
            inds = torch.tensor(inds)
            if max(inds) >= ys.shape[1] or min(inds) < 0:
                raise ValueError("inds contain indices where xs and ys are not defined")
        zs = self._combine(xs, ys)  # interleaved x and y in n_points dim i.e. x1, y1, x2, y2, ...
        embeds = self._read_in(zs)
        backbone_output = self._backbone(
            inputs_embeds=embeds, output_hidden_states=output_hidden_states, return_dict=True
        )
        output = backbone_output.last_hidden_state
        prediction = self._read_out(output)
        if not output_hidden_states:
            return prediction[:, ::2, 0][:, inds]  # predict only on xs
        return prediction[:, ::2, 0][:, inds], backbone_output.hidden_states


def build_model(model_cfg, n_dims, n_positions):
    """TransformerModel from the config's "model" cell (n_layer, n_embd, n_head, pos_encode)."""
    family = model_cfg.get("family", "gpt2")
    if family != "gpt2":
        raise ValueError(f"unknown model family {family!r}")
    return TransformerModel(
        n_dims=n_dims,
        n_positions=n_positions,
        n_embd=model_cfg["n_embd"],
        n_layer=model_cfg["n_layer"],
        n_head=model_cfg["n_head"],
        pos_encode=model_cfg.get("pos_encode", False),
    )


def count_params(model, trainable_only=True):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
