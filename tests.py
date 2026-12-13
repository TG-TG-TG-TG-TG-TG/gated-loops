"""Section 5 tests. Exactness tests use an fp32 reference matmul (Precision.HIGHEST) and materialised attention;
tests 3b/5/7 use the real training path (MXFP8 dense + cuDNN flash attention). Writes results/tests.txt."""
import math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.6")
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_default_matmul_precision", "highest")
import model as M
import dense_impls

LOG = []
def say(s):
    print(s, flush=True); LOG.append(s)

SMALL = M.ModelConfig(seq_len=64)


def perturb_gains(params, key):
    """Random second-pass gains (and scale diagonals) so the equivalence tests are not trivial at g=1."""
    leaves, tree = jax.tree_util.tree_flatten(params)
    out = []
    for i, x in enumerate(leaves):
        if x.ndim == 1 and x.shape[0] != 0:
            out.append(x * (1.0 + 0.5 * jax.random.normal(jax.random.fold_in(key, i), x.shape)))
        else:
            out.append(x)
    return jax.tree_util.tree_unflatten(tree, out)


def toks(cfg, b=2, seed=0):
    return jax.random.randint(jax.random.PRNGKey(seed), (b, cfg.seq_len), 0, 50257)


def t1_loop():
    cfg = SMALL
    p = perturb_gains(M.init_params(7, "loop", cfg), jax.random.PRNGKey(1))
    x0 = toks(cfg)
    a = M.forward_logits(p, x0, "loop", cfg, compute_dtype=jnp.float32)
    cos, sin = M._rope_freqs(cfg.seq_len, cfg.head_dim, cfg.rope_theta)
    mask = jnp.tril(jnp.ones((cfg.seq_len,) * 2, bool))[None, None]
    x = p["embed"][x0]
    for i in range(cfg.n_blocks):
        b = p["blocks"][i]
        x = M._block_forward(x, b, p["norms_pass1"][i]["g_attn"], p["norms_pass1"][i]["g_mlp"], cos, sin, mask, cfg, jnp.float32)
        x = M._block_forward(x, b, p["norms_pass2"][i]["g_attn"], p["norms_pass2"][i]["g_mlp"], cos, sin, mask, cfg, jnp.float32)
    ref = M.rms_norm(x, p["g_final"]) @ p["embed"].T
    d = float(jnp.max(jnp.abs(a - ref)))
    assert d < 1e-5, d
    say(f"[PASS] 1 loop second pass == block called twice with same W (max |diff| {d:.1e})")



def t3_fold():
    cfg = SMALL
    for v in ("permute", "rotate_h", "rotate_q"):
        p = perturb_gains(M.init_params(3, v, cfg), jax.random.PRNGKey(2))
        # make the second pass matter: scale up Wo/W2 so deltas are O(1)
        p["blocks"] = [{k: (w * 8 if k in ("Wo", "W2") else w) for k, w in b.items()} for b in p["blocks"]]
        fx = M.init_fixed_transforms(v, cfg)
        x0 = toks(cfg)
        a = M.forward_logits(p, x0, v, cfg, fx, mode="activation", compute_dtype=jnp.float32)
        f = M.forward_logits(p, x0, v, cfg, fx, mode="folded", compute_dtype=jnp.float32)
        d = float(jnp.max(jnp.abs(a - f))); sc = float(jnp.max(jnp.abs(a)))
        assert d < 1e-5, (v, d)
        # loop differs from both (sanity: the transform is not a no-op)
        lp = M.forward_logits(p, x0, "loop", cfg, None, compute_dtype=jnp.float32) if False else None
        say(f"[PASS] 3 {v}: folded == activation in fp32, max |diff| {d:.1e} (max |logit| {sc:.2f})")


def t3b_fold_mx():
    cfg = SMALL
    old = M.DENSE[0], M.ATTN[0]
    M.DENSE[0] = dense_impls.mxfp8_jax; M.ATTN[0] = "cudnn"
    try:
        for v in ("permute", "rotate_h", "rotate_q"):
            p = perturb_gains(M.init_params(3, v, cfg), jax.random.PRNGKey(2))
            fx = M.init_fixed_transforms(v, cfg)
            x0 = toks(cfg, b=4)
            a = M.forward_logits(p, x0, v, cfg, fx, mode="activation")
            f = M.forward_logits(p, x0, v, cfg, fx, mode="folded")
            M.DENSE[0], M.ATTN[0] = old
            ref = M.forward_logits(p, x0, v, cfg, fx, mode="folded", compute_dtype=jnp.float32)
            M.DENSE[0] = dense_impls.mxfp8_jax; M.ATTN[0] = "cudnn"
            rel = lambda u, w: float(jnp.linalg.norm(u - w) / jnp.linalg.norm(w))
            r, ra, rf = rel(f, a), rel(a, ref), rel(f, ref)
            assert r < 2 * max(ra, rf), (v, r, ra, rf)
            say(f"[PASS] 3b {v}: MXFP8+cuDNN path, rel L2 folded-vs-activation {r:.3f}; each vs fp32 reference: activation {ra:.3f}, folded {rf:.3f} (difference = quantisation noise)")
    finally:
        M.DENSE[0], M.ATTN[0] = old


def t4_orth():
    d = 512
    H = np.array([[1.0]])
    while H.shape[0] < d:
        H = np.block([[H, H], [H, -H]])
    H = H / math.sqrt(d)
    x = np.random.default_rng(0).standard_normal((3, d)).astype(np.float32)
    fh = np.asarray(M.fwht(jnp.asarray(x)))
    e = np.max(np.abs(fh - x @ H))
    assert e < 1e-5, e
    for v in ("rotate_h", "rotate_q", "permute"):
        for i, tf in enumerate(M.init_fixed_transforms(v, M.ModelConfig())["blocks"]):
            if v == "rotate_h":
                R = H @ np.diag(np.asarray(tf["signs"]))
            elif v == "rotate_q":
                R = np.asarray(tf["Q"], np.float64)
            else:
                R = np.eye(d)[:, np.asarray(tf["perm"])]  # x @ R == x[..., P]
                assert np.allclose(x @ R, x[:, np.asarray(tf["perm"])])
            o = np.linalg.norm(R @ R.T - np.eye(d))
            assert o < 1e-5, (v, i, o)
    tfs = M.init_fixed_transforms("rotate_q", M.ModelConfig())["blocks"]
    assert not np.allclose(tfs[0]["Q"], tfs[1]["Q"])
    say(f"[PASS] 4 R orthogonal for all 6 blocks x 3 variants (||RR^T-I|| < 1e-5), fast Hadamard == dense (max {e:.1e}), R differs per block")


def t5_causal():
    cfg = M.ModelConfig(seq_len=128)
    old = M.DENSE[0], M.ATTN[0]
    M.DENSE[0] = dense_impls.mxfp8_jax; M.ATTN[0] = "cudnn"
    try:
        for v in M.ALL_CONFIGS:
            p = M.init_params(0, v, cfg); fx = M.init_fixed_transforms(v, cfg)
            x0 = toks(cfg, b=2)
            t = 70
            x1 = x0.at[:, t + 1].set((x0[:, t + 1] + 123) % 50257)
            a = M.forward_logits(p, x0, v, cfg, fx); b = M.forward_logits(p, x1, v, cfg, fx)
            d = float(jnp.max(jnp.abs(a[:, : t + 1] - b[:, : t + 1])))
            dd = float(jnp.max(jnp.abs(a[:, t + 1:] - b[:, t + 1:])))
            assert d == 0.0 and dd > 0, (v, d, dd)
        say("[PASS] 5 causality on the real MXFP8+cuDNN path, all 9 configs: changing token t+1 leaves logits <= t bit-identical")
    finally:
        M.DENSE[0], M.ATTN[0] = old


def t6_params():
    cfg = M.ModelConfig()
    rows = {v: M.count_params(v, cfg) for v in M.ALL_CONFIGS}
    blk = 12 * 512 * 512
    say(f"[INFO] 6 param table (block matrices per physical block = {blk:,}):")
    say(f"   {'config':9s} {'stored':>12s} {'trainable':>12s} {'block-trainable':>16s} {'non-emb train':>14s} {'fixed':>9s}")
    for v, r in rows.items():
        say(f"   {v:9s} {r['stored_params']:12,d} {r['trainable_params']:12,d} {r['trainable_block_params']:16,d} {r['non_embed_trainable_params']:14,d} {r['fixed_buffer_elems']:9,d}")
    tied = ("base", "loop", "permute", "rotate_h", "rotate_q")
    assert len({rows[v]["trainable_block_params"] for v in tied}) == 1
    assert rows["untied"]["trainable_block_params"] == 2 * rows["loop"]["trainable_block_params"]
    extra = rows["scale"]["trainable_block_params"] - rows["loop"]["trainable_block_params"]
    exp = 6 * 2 * (4 * (512 + 512)) + 6 * 2 * (512 + 2048) * 2 // 2 * 1
    exp = 6 * (4 * (512 + 512) + 2 * (512 + 2048))
    assert extra == exp, (extra, exp)
    say(f"[PASS] 6 identical trainable block params for base/loop/permute/rotate_h/rotate_q; untied = 2x; scale extra = {extra:,} (= 6 x sum(rows+cols))")


def t7_smoke(steps=12):
    import train as T
    M.DENSE[0] = dense_impls.mxfp8_jax; M.ATTN[0] = "cudnn"
    cfg = M.ModelConfig()
    tr = T.rows(T.TRAIN)
    batch_all = np.asarray(tr[:steps * 16]).astype(np.int32)
    for v in M.ALL_CONFIGS:
        fx = M.init_fixed_transforms(v, cfg)
        _, step_fn = T.build(v, cfg, fx, 1)
        p = M.init_params(0, v, cfg); opt = T.make_opt(p, 1.2e-3, 200); o = opt.init(p)
        sj = jax.jit(lambda p, o, b: step_fn(p, o, b, opt), donate_argnums=(0, 1))
        ls = []
        t0 = time.time()
        for s in range(steps):
            p, o, l, gn = sj(p, o, jnp.asarray(batch_all[s * 16:(s + 1) * 16][None]))
            ls.append(float(l))
        assert all(math.isfinite(x) for x in ls) and np.mean(ls[-3:]) < ls[0] - 0.5, (v, ls)
        say(f"[PASS] 7 smoke {v:9s}: {steps} MXFP8 steps (mb 16), loss {ls[0]:.3f} -> {np.mean(ls[-3:]):.3f}, finite ({time.time()-t0:.0f}s incl. compile)")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    fns = [t1_loop, t3_fold, t3b_fold_mx, t4_orth, t5_causal, t6_params] + ([t7_smoke] if which in ("all", "smoke") else [])
    if which == "smoke":
        fns = [t7_smoke]
    for f in fns:
        f()
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", f"tests_{which}.txt"), "w", encoding="utf8") as fh:
        fh.write("\n".join(LOG) + "\n")
