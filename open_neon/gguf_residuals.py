"""Inference-only adapter for Gemma 4 26B-A4B b13810 evaluation callbacks."""
import torch
from torch import nn
from .main import AttentionResidual, BlockAttnResState, NeonConfig


class GemmaResiduals(nn.Module):
    """Replace Gemma's residual stream at each post-add boundary.

    At strength 1, use only Open-Neon candidates (no Gemma layer output
    multiplier). Intermediate strengths blend with the current native add.
    """
    def __init__(self, mode="block"):
        super().__init__()
        cfg = NeonConfig()
        self.mode = mode
        self.match_rms = False
        self.prior = None
        self.site_strengths = None
        self.block_size = 2 * cfg.depth // cfg.attn_res_num_blocks
        self.reads = nn.ModuleList(
            AttentionResidual(cfg.dim, cfg.rms_norm_eps)
            for _ in range(2 * cfg.depth + 1)
        )

    def begin(self, strength):
        if not 0 <= strength <= 1:
            raise ValueError("strength must be between zero and one")
        self.strength = strength
        self.state = None
        self.step = 0
        self.pending = False

    def forward(self, name, value):
        if self.state is None:
            if name != "inp_scaled":
                raise RuntimeError(f"missing embedding before {name}")
            self.state = BlockAttnResState(value.clone(), self.mode, self.block_size)
            return False
        layer = self.step // 2
        attention = self.step % 2 == 0
        post = "attn_post_norm" if attention else "ffn_post_norm"
        out = "attn_out" if attention else "l_out"
        if not self.pending and name == f"{post}-{layer}":
            self.state.update(value.clone())
            self.pending = True
            return False
        if not self.pending or not (name == f"{out}-{layer}" or
                                    (self.step == 59 and name == "h_nextn")):
            raise RuntimeError(f"unexpected {name} at step {self.step}, pending={self.pending}")
        self.pending = False
        self.step += 1
        if self.strength == 0:
            return False
        read = self.reads[self.step]
        candidates = self.state.get_candidates()
        if self.prior is None:
            result = read(candidates)
        else:
            if self.mode != "full":
                raise ValueError("layer scale prior requires full history")
            values = torch.stack(candidates)
            coeff = self.prior[self.step, :len(candidates)]
            logits = torch.einsum("d,nbtd->nbt", read.query, read.key_norm(values))
            weights = (logits + coeff.log()[:, None, None]).softmax(0) * coeff.sum()
            result = torch.einsum("nbt,nbtd->btd", weights, values)
        if self.match_rms:
            # Optional scale control, separate from the stock Open-Neon read.
            result = result * (value.norm(dim=-1, keepdim=True) /
                               result.norm(dim=-1, keepdim=True).clamp_min(1e-12))
        blend = self.strength if self.site_strengths is None else float(self.site_strengths[self.step-1])
        value.lerp_(result, blend)
        return True
