"""Tests for the gated second pass (gate_loop and its controls). Writes results/tests_gates.txt.
usage: bash run.sh tests_gates.py"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.6")
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_default_matmul_precision", "highest")
import model as M
import dense_impls
import tests as TT
from tests import perturb_gains, toks, SMALL

say = TT.say


def big_out(p):  # make the second pass matter: Wo/W2 x8 so deltas are O(1)
    p["blocks"] = [{k: (w * 8 if k in ("Wo", "W2") else w) for k, w in b.items()} for b in p["blocks"]]
    return p


def with_gates(p, a, m):
    q = dict(p); q["gates"] = [{"attn": jnp.full((), a, jnp.float32), "mlp": jnp.full((), m, jnp.float32)} for _ in p["gates"]]
    return q


def t1_gate_one_is_loop():
    cfg = SMALL
    p = big_out(perturb_gains(M.init_params(3, "gate_loop", cfg), jax.random.PRNGKey(2)))
    pl = {k: v for k, v in p.items() if k != "gates"}
    g1 = M.forward_logits(with_gates(p, 1.0, 1.0), toks(cfg), "gate_loop", cfg, None, compute_dtype=jnp.float32)
    lp = M.forward_logits(pl, toks(cfg), "loop", cfg, None, compute_dtype=jnp.float32)
    d = float(jnp.max(jnp.abs(g1 - lp)))
    assert d == 0.0, d
    say(f"[PASS] 1 gates = 1: gate_loop logits == loop logits with the same weights (max |diff| {d:.1e}, fp32)")


def t2_gate_zero_switches_pass2_off():
    cfg = SMALL
    p = big_out(perturb_gains(M.init_params(3, "gate_loop", cfg), jax.random.PRNGKey(2)))
    assert all(float(g["attn"]) == 0.0 and float(g["mlp"]) == 0.0 for g in p["gates"]), "gates must start at 0"
    q = dict(p); q["norms_pass2"] = jax.tree_util.tree_map(lambda g: g * 3.0 + 0.5, p["norms_pass2"])   # change pass-2 inputs
    a = M.forward_logits(p, toks(cfg), "gate_loop", cfg, None, compute_dtype=jnp.float32)
    b = M.forward_logits(q, toks(cfg), "gate_loop", cfg, None, compute_dtype=jnp.float32)
    d0 = float(jnp.max(jnp.abs(a - b)))
    half = M.forward_logits(with_gates(p, 0.5, 0.5), toks(cfg), "gate_loop", cfg, None, compute_dtype=jnp.float32)
    dh = float(jnp.max(jnp.abs(a - half)))

    def loss(gs):
        lg = M.forward_logits({**p, "gates": gs}, toks(cfg), "gate_loop", cfg, None, compute_dtype=jnp.float32)
        return jnp.mean(jax.nn.logsumexp(lg, -1))
    gr = jax.grad(loss)(p["gates"])
    gmin = min(abs(float(x)) for x in jax.tree_util.tree_leaves(gr))
    assert d0 == 0.0 and dh > 1e-2 and gmin > 0, (d0, dh, gmin)
    say(f"[PASS] 2 gates start at 0 and then pass 2 has no effect (changing every pass-2 norm gain: max |diff| {d0:.1e}); "
        f"gates = 0.5 changes the logits (max {dh:.2f}); every gate gets a non-zero gradient at 0 (min |g| {gmin:.1e})")


def t3_gate_lr():
    import train as T
    cfg = SMALL
    p = M.init_params(0, "gate_loop", cfg)
    g = jax.tree_util.tree_map(lambda x: jax.random.normal(jax.random.PRNGKey(x.size % 97), x.shape) * 1e-3 + 1e-4, p)
    us = {}
    for v in ("gate_loop_lr1", "gate_loop"):
        opt = T.make_opt(p, 6e-4, 100, v); st = opt.init(p)
        for _ in range(3):
            u, st = opt.update(g, st, p)
        us[v] = u
    r = [float(a / b) for a, b in zip(jax.tree_util.tree_leaves(us["gate_loop"]["gates"]), jax.tree_util.tree_leaves(us["gate_loop_lr1"]["gates"]))]
    same = all(bool(jnp.all(a == b)) for a, b in zip(jax.tree_util.tree_leaves(us["gate_loop"]["blocks"]),
                                                    jax.tree_util.tree_leaves(us["gate_loop_lr1"]["blocks"])))
    wd = jax.tree_util.tree_leaves(M.weight_decay_mask(p)["gates"])
    assert all(abs(x - 30) < 1e-3 for x in r) and same and not any(wd), (min(r), max(r), same, wd)
    say(f"[PASS] 3 gate update is exactly 30x the 1x control's (ratios {min(r):.4f}..{max(r):.4f}, same grads, 3 steps); "
        "every other update identical; no weight decay on gates")


def t4_causal_params():
    cfg = M.ModelConfig(seq_len=128)
    old = M.DENSE[0], M.ATTN[0]
    M.DENSE[0] = dense_impls.mxfp8_jax; M.ATTN[0] = "cudnn"
    try:
        p = with_gates(M.init_params(0, "gate_loop", cfg), -0.7, 0.4); x0 = toks(cfg, b=2); t = 70
        x1 = x0.at[:, t + 1].set((x0[:, t + 1] + 123) % 50257)
        a = M.forward_logits(p, x0, "gate_loop", cfg, None); b = M.forward_logits(p, x1, "gate_loop", cfg, None)
        assert float(jnp.max(jnp.abs(a[:, :t + 1] - b[:, :t + 1]))) == 0.0 and float(jnp.max(jnp.abs(a[:, t + 1:] - b[:, t + 1:]))) > 0
    finally:
        M.DENSE[0], M.ATTN[0] = old
    c = M.ModelConfig()
    n = {v: M.count_params(v, c)["trainable_params"] for v in ("loop", "gate_loop", "base")}
    assert n["gate_loop"] - n["loop"] == 2 * c.n_blocks, n
    say(f"[PASS] 4 causality bit-exact on MXFP8+cuDNN with non-zero gates; trainable params gate_loop {n['gate_loop']:,} = loop "
        f"{n['loop']:,} + {n['gate_loop'] - n['loop']} (base {n['base']:,})")


if __name__ == "__main__":
    for f in (t1_gate_one_is_loop, t2_gate_zero_switches_pass2_off, t3_gate_lr, t4_causal_params):
        f()
    open(os.path.join(HERE, "results", "tests_gates.txt"), "w", encoding="utf8").write("\n".join(TT.LOG) + "\n")
