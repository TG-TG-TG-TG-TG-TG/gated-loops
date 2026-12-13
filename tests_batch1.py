"""Tests for the batch-1 variants (sign, roth_attn, roth_mlp, loop_mup, scale_fast). Writes results/tests_batch1.txt.
usage: bash run.sh tests_batch1.py"""
import math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.6")
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_default_matmul_precision", "highest")
import model as M
import dense_impls
from tests import say, LOG, perturb_gains, toks, SMALL

NEW = ("sign", "roth_attn", "roth_mlp", "loop_mup", "scale_fast")


def big_out(p):  # make the second pass matter: Wo/W2 x8 so deltas are O(1)
    p["blocks"] = [{k: (w * 8 if k in ("Wo", "W2") else w) for k, w in b.items()} for b in p["blocks"]]
    return p


def t1_sign_fold():
    cfg = SMALL; v = "sign"
    p = big_out(perturb_gains(M.init_params(3, v, cfg), jax.random.PRNGKey(2))); fx = M.init_fixed_transforms(v, cfg)
    x0 = toks(cfg)
    a = M.forward_logits(p, x0, v, cfg, fx, mode="activation", compute_dtype=jnp.float32)
    f = M.forward_logits(p, x0, v, cfg, fx, mode="folded", compute_dtype=jnp.float32)
    lp = M.forward_logits(p, x0, "loop", cfg, None, compute_dtype=jnp.float32)
    d = float(jnp.max(jnp.abs(a - f))); dl = float(jnp.max(jnp.abs(f - lp)))
    assert d < 1e-5 and dl > 1e-2, (d, dl)
    s = np.asarray(fx["blocks"][0]["signs"]); assert set(np.unique(s)) == {-1.0, 1.0}
    rh = np.asarray(M.init_fixed_transforms("rotate_h", cfg)["blocks"][0]["signs"]); assert np.array_equal(s, rh)
    say(f"[PASS] 1 sign: folded == activation in fp32 (max |diff| {d:.1e}); differs from loop (max {dl:.2f}); signs = rotate-H's signs")


def t2_sign_mx_exact():
    """MXFP8 GEMM with the sign diagonal moved between operands: x*s @ W  vs  x @ diag(s) W (what folding does).
    e4m3 is sign-magnitude and each 32-block's ue8m0 scale depends on |values| only, so both must be BIT-identical in the
    forward GEMM and in both backward GEMMs. Permute (moving which values share a 32-block) is shown for contrast.
    (Whole-model folded-vs-activation is not bit-exact for any variant: activation mode applies the pass-2 norm gain on the
    activation side and recovers the update by an fp32 subtraction, which changes rounding before quantisation.)"""
    rng = np.random.default_rng(0)
    M_, K, N = 256, 512, 2048
    x = jnp.asarray((rng.standard_t(3, (M_, K)) * 0.5).astype(np.float32)).astype(jnp.bfloat16)   # heavy tails
    w = jnp.asarray((rng.standard_normal((K, N)) * 0.02).astype(np.float32)).astype(jnp.bfloat16)
    g = jnp.asarray(rng.standard_normal((M_, N)).astype(np.float32)).astype(jnp.bfloat16)
    s = jnp.asarray(rng.choice([-1.0, 1.0], K).astype(np.float32)).astype(jnp.bfloat16)
    perm = jnp.asarray(rng.permutation(K)); inv = jnp.argsort(perm)
    mx = dense_impls.mxfp8_jax

    def run(xa, wa):
        y, vjp = jax.vjp(mx, xa, wa); dx, dw = vjp(g); return y, dx, dw
    res = {}
    for name, (xa, wa, back) in {
        "sign": (x * s, w, lambda dx, dw: (dx * s, dw)),                     # activation-side signs; grads mapped to x, W
        "permute": (x[:, perm], w, lambda dx, dw: (dx[:, inv], dw)),
    }.items():
        y1, dx1, dw1 = run(xa, wa); dx1, dw1 = back(dx1, dw1)
        if name == "sign":
            y2, dx2, dw2 = run(x, s[:, None] * w); dw2 = s[:, None] * dw2      # folded: signs in the weight rows
        else:
            y2, dx2, dw2 = run(x, w[inv, :]); dw2 = dw2[perm, :]
        f = lambda a, b: (float(jnp.mean(a != b)), float(jnp.max(jnp.abs(a.astype(jnp.float32) - b.astype(jnp.float32)))))
        res[name] = (f(y1, y2), f(dx1, dx2), f(dw1, dw2))
    sg, pm = res["sign"], res["permute"]
    assert all(r[0] == 0.0 for r in sg), sg
    say(f"[PASS] 2 sign under MXFP8: x*s @ W and x @ diag(s)W are bit-identical in forward, dgrad and wgrad "
        f"(fraction differing: {sg[0][0]:.0%}, {sg[1][0]:.0%}, {sg[2][0]:.0%}); permute for contrast: "
        f"{100*pm[0][0]:.3f}% / {100*pm[1][0]:.3f}% / {100*pm[2][0]:.3f}% of outputs differ")


def t3_split():
    """roth_attn / roth_mlp folded == explicit reference built from the block with one half switched off."""
    cfg = SMALL
    cos, sin = M._rope_freqs(cfg.seq_len, cfg.head_dim, cfg.rope_theta)
    mask = jnp.tril(jnp.ones((cfg.seq_len,) * 2, bool))[None, None]
    for v in ("roth_attn", "roth_mlp"):
        p = big_out(perturb_gains(M.init_params(5, v, cfg), jax.random.PRNGKey(4))); fx = M.init_fixed_transforms(v, cfg)
        x0 = toks(cfg)
        f = M.forward_logits(p, x0, v, cfg, fx, mode="folded", compute_dtype=jnp.float32)
        x = p["embed"][x0]
        for i in range(cfg.n_blocks):
            b, n1, n2, tf = p["blocks"][i], p["norms_pass1"][i], p["norms_pass2"][i], fx["blocks"][i]
            x = M._block_forward(x, b, n1["g_attn"], n1["g_mlp"], cos, sin, mask, cfg, jnp.float32)
            attn_only = dict(b, W2=jnp.zeros_like(b["W2"])); mlp_only = dict(b, Wo=jnp.zeros_like(b["Wo"]))
            R = lambda z: M._rotate_in(z, "rotate_h", tf); Rt = lambda z: M._rotate_out(z, "rotate_h", tf)
            if v == "roth_attn":
                xr = R(x); x = x + Rt(M._block_forward(xr, attn_only, n2["g_attn"], n2["g_mlp"], cos, sin, mask, cfg, jnp.float32) - xr)
                x = M._block_forward(x, mlp_only, n2["g_attn"], n2["g_mlp"], cos, sin, mask, cfg, jnp.float32)
            else:
                x = M._block_forward(x, attn_only, n2["g_attn"], n2["g_mlp"], cos, sin, mask, cfg, jnp.float32)
                xr = R(x); x = x + Rt(M._block_forward(xr, mlp_only, n2["g_attn"], n2["g_mlp"], cos, sin, mask, cfg, jnp.float32) - xr)
        ref = M.rms_norm(x, p["g_final"]) @ p["embed"].T
        d = float(jnp.max(jnp.abs(f - ref))); sc = float(jnp.max(jnp.abs(ref)))
        full = M.forward_logits(p, x0, "rotate_h", cfg, M.init_fixed_transforms("rotate_h", cfg), compute_dtype=jnp.float32)
        lp = M.forward_logits(p, x0, "loop", cfg, None, compute_dtype=jnp.float32)
        dr, dl = float(jnp.max(jnp.abs(f - full))), float(jnp.max(jnp.abs(f - lp)))
        assert d < 1e-4 * max(1.0, sc) and dr > 1e-2 and dl > 1e-2, (v, d, dr, dl)
        say(f"[PASS] 3 {v}: folded == explicit half-rotated reference in fp32 (max |diff| {d:.1e}, max |logit| {sc:.1f}); "
            f"differs from rotate-H ({dr:.2f}) and from loop ({dl:.2f})")


def t4_mup():
    cfg = M.ModelConfig()
    pm, pl = M.init_params(0, "loop_mup", cfg), M.init_params(0, "loop", cfg)
    sm, sl = float(jnp.std(pm["blocks"][0]["Wo"])), float(jnp.std(pl["blocks"][0]["Wo"]))
    assert abs(sm / (0.02 / math.sqrt(12)) - 1) < 0.01 and abs(sl / (0.02 / math.sqrt(24)) - 1) < 0.01, (sm, sl)
    assert bool(jnp.all(pm["blocks"][0]["Wq"] == pl["blocks"][0]["Wq"]))
    c = SMALL; p = perturb_gains(M.init_params(7, "loop_mup", c), jax.random.PRNGKey(1)); x0 = toks(c)
    a = M.forward_logits(p, x0, "loop_mup", c, compute_dtype=jnp.float32)
    cos, sin = M._rope_freqs(c.seq_len, c.head_dim, c.rope_theta); mask = jnp.tril(jnp.ones((c.seq_len,) * 2, bool))[None, None]
    x = p["embed"][x0]
    for i in range(c.n_blocks):
        b = p["blocks"][i]
        x = M._block_forward(x, b, p["norms_pass1"][i]["g_attn"], p["norms_pass1"][i]["g_mlp"], cos, sin, mask, c, jnp.float32, 0.5)
        x = M._block_forward(x, b, p["norms_pass2"][i]["g_attn"], p["norms_pass2"][i]["g_mlp"], cos, sin, mask, c, jnp.float32, 0.5)
    d = float(jnp.max(jnp.abs(a - M.rms_norm(x, p["g_final"]) @ p["embed"].T)))
    assert d < 1e-5, d
    say(f"[PASS] 4 loop_mup: W_o/W_2 init std {sm:.5f} = 0.02/sqrt(2*6) (loop: {sl:.5f} = 0.02/sqrt(2*12)); every residual branch x 1/2 "
        f"in both passes (max |diff| vs reference {d:.1e})")


def t5_scale_lr():
    import optax, train as T
    cfg = SMALL
    p = M.init_params(0, "scale_fast", cfg)
    g = jax.tree_util.tree_map(lambda x: jax.random.normal(jax.random.PRNGKey(x.size % 97), x.shape) * 1e-3, p)
    us = {}
    for v in ("scale", "scale_fast"):
        opt = T.make_opt(p, 6e-4, 100, v); st = opt.init(p)
        for _ in range(3):
            u, st = opt.update(g, st, p)
        us[v] = u
    rs = [float(jnp.max(jnp.abs(a / b))) for a, b in zip(jax.tree_util.tree_leaves(us["scale_fast"]["scales"]),
                                                       jax.tree_util.tree_leaves(us["scale"]["scales"]))]
    rmin = [float(jnp.min(jnp.abs(a / b))) for a, b in zip(jax.tree_util.tree_leaves(us["scale_fast"]["scales"]),
                                                          jax.tree_util.tree_leaves(us["scale"]["scales"]))]
    same = all(bool(jnp.all(a == b)) for a, b in zip(jax.tree_util.tree_leaves(us["scale_fast"]["blocks"]),
                                                    jax.tree_util.tree_leaves(us["scale"]["blocks"])))
    assert abs(max(rs) - 30) < 1e-3 and abs(min(rmin) - 30) < 1e-3 and same, (max(rs), min(rmin), same)
    say("[PASS] 5 scale_fast: Adam update of the a/b scale vectors is exactly 30x scale's (same grads, 3 steps); block-matrix updates identical")


def t6_causal_params():
    cfg = M.ModelConfig(seq_len=128)
    old = M.DENSE[0], M.ATTN[0]
    M.DENSE[0] = dense_impls.mxfp8_jax; M.ATTN[0] = "cudnn"
    try:
        for v in NEW:
            p = M.init_params(0, v, cfg); fx = M.init_fixed_transforms(v, cfg); x0 = toks(cfg, b=2); t = 70
            x1 = x0.at[:, t + 1].set((x0[:, t + 1] + 123) % 50257)
            a = M.forward_logits(p, x0, v, cfg, fx); b = M.forward_logits(p, x1, v, cfg, fx)
            assert float(jnp.max(jnp.abs(a[:, :t + 1] - b[:, :t + 1]))) == 0.0 and float(jnp.max(jnp.abs(a[:, t + 1:] - b[:, t + 1:]))) > 0, v
    finally:
        M.DENSE[0], M.ATTN[0] = old
    c = M.ModelConfig()
    rows = {v: M.count_params(v, c) for v in ("loop",) + NEW}
    for v in ("sign", "roth_attn", "roth_mlp", "loop_mup"):
        assert rows[v]["trainable_params"] == rows["loop"]["trainable_params"], v
    assert rows["scale_fast"]["trainable_params"] == M.count_params("scale", c)["trainable_params"]
    say("[PASS] 6 causality bit-exact on MXFP8+cuDNN for all 5 new variants; trainable params: sign/roth_attn/roth_mlp/loop_mup = loop "
        f"({rows['loop']['trainable_params']:,}), scale_fast = scale ({rows['scale_fast']['trainable_params']:,})")


def t7_smoke(steps=12):
    import train as T
    M.DENSE[0] = dense_impls.mxfp8_jax; M.ATTN[0] = "cudnn"
    cfg = M.ModelConfig(); tr = T.rows(T.TRAIN); batch_all = np.asarray(tr[:steps * 16]).astype(np.int32)
    for v in NEW:
        fx = M.init_fixed_transforms(v, cfg); _, step_fn = T.build(v, cfg, fx, 1)
        p = M.init_params(0, v, cfg); opt = T.make_opt(p, 1.2e-3, 200, v); o = opt.init(p)
        sj = jax.jit(lambda p, o, b: step_fn(p, o, b, opt), donate_argnums=(0, 1))
        ls = []; t0 = time.time()
        for s in range(steps):
            p, o, l, gn = sj(p, o, jnp.asarray(batch_all[s * 16:(s + 1) * 16][None])); ls.append(float(l))
        assert all(math.isfinite(x) for x in ls) and np.mean(ls[-3:]) < ls[0] - 0.5, (v, ls)
        say(f"[PASS] 7 smoke {v:10s}: {steps} MXFP8 steps, loss {ls[0]:.3f} -> {np.mean(ls[-3:]):.3f} ({time.time()-t0:.0f}s incl. compile)")


if __name__ == "__main__":
    for f in (t1_sign_fold, t2_sign_mx_exact, t3_split, t4_mup, t5_scale_lr, t6_causal_params, t7_smoke):
        f()
    with open(os.path.join(HERE, "results", "tests_batch1.txt"), "w", encoding="utf8") as fh:
        fh.write("\n".join(LOG) + "\n")
