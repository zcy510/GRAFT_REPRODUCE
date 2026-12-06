"""Phase forgetting (train.py --forget_phase): gradient_routing.forget_phase_intervene re-initialises the FORGET side
of every dual adapter (output exactly 0, as at step 0) or scales its output by alpha, leaves RETAIN untouched, and a
cleared optimizer state is re-created lazily on the next step."""
import torch
import torch.nn as nn

import gradient_routing as gr


def _adapter(seed=0):
    torch.manual_seed(seed)
    base = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 16))
    holder = nn.Module()
    holder.mlp = gr.DualMLPAdapter(base, 16, 8, 8)
    with torch.no_grad():
        for p in holder.mlp.get_forget_params() + holder.mlp.get_retain_params():
            p.add_(0.1 * torch.randn_like(p))   # trained, non-zero adapters
    return holder


def _forget_out(ad, x):
    ad.retain_scale, ad.forget_scale = 0.0, 1.0
    return ad(x) - ad.base_mlp(x)


def test_shrink_scales_forget_output():
    m = _adapter(); ad = m.mlp; x = torch.randn(4, 16)
    before = _forget_out(ad, x).detach().clone()
    retain = [p.detach().clone() for p in ad.get_retain_params()]
    assert gr.forget_phase_intervene(m, "shrink", 0.3) == 1
    assert torch.allclose(_forget_out(ad, x), 0.3 * before, atol=1e-5)
    assert all(torch.equal(a, b) for a, b in zip(retain, ad.get_retain_params()))


def test_reset_zeroes_forget_output_keeps_retain():
    m = _adapter(); ad = m.mlp; x = torch.randn(4, 16)
    retain = [p.detach().clone() for p in ad.get_retain_params()]
    assert gr.forget_phase_intervene(m, "reset") == 1
    assert _forget_out(ad, x).abs().max().item() == 0.0
    assert all(torch.equal(a, b) for a, b in zip(retain, ad.get_retain_params()))


def test_cleared_optimizer_state_reinitialises():
    m = _adapter(); ad = m.mlp; x = torch.randn(4, 16)
    ad.retain_scale = ad.forget_scale = 1.0
    opt = torch.optim.AdamW(ad.get_retain_params() + ad.get_forget_params(), lr=1e-3)
    ad(x).sum().backward(); opt.step(); opt.zero_grad()
    for p in ad.get_forget_params():
        opt.state[p].clear()
    assert all(len(opt.state[p]) > 0 for p in ad.get_retain_params())
    ad(x).sum().backward(); opt.step()
    assert all(int(opt.state[p]["step"]) == 1 for p in ad.get_forget_params())
    assert all(int(opt.state[p]["step"]) == 2 for p in ad.get_retain_params())
