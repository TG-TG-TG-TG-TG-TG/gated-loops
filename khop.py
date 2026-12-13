"""k-hop reasoning test (Depo-style, Allen-Zhu Physics of LMs 4.1; cf. Saunshi et al. 2025, arXiv 2502.17416).

Each sample is a fresh random cyclic permutation pi over n = 12 items, drawn from a pool of 64 item tokens, so nothing
can be memorised: every hop has to be done in context.
    <bos> x1 y1 x2 y2 ... x12 y12 <sep> q > > ... > = a        (edges x -> y = pi(x) in random order, k '>' markers)
target a = pi^k(q); loss only on a. Training draws k uniformly from 1..8; evaluation k = 1..12 (9..12 never trained:
length/depth extrapolation). Accuracy = argmax over the 64 item tokens at the '=' position, 2,048 fixed test
samples per k (fixed test seed, identical for every arm).

Extra-pass test (evaluation only): for every non-base arm, also evaluate with the pass-2 computation of each block
applied 2 or 3 times (n_passes = 3, 4; model.forward_logits(n_passes=...)): loop repeats the same block, rotate-H
repeats the same rotated block, untied repeats its second block.

Model = Capo's small model (d 128, 4 heads, 4 physical blocks, MLP 4d, tied head), MXFP8 dense layers (fwd + both
bwd), XLA attention (T = 47 is too short for cuDNN flash). AdamW lr 1e-3, wd 0.1, batch 256, 15,000 steps, 2% warmup,
cosine to 10%. All settings fixed before any run; identical for every arm.

v2 (--dense_sup, after v1 failed its calibration on 2026-12-11: loop s0 stayed at 1/12 for every k incl. k=1):
the loss is also applied at every '>' marker j, whose target is pi^j(q) (intermediate hops supervised, still latent: no
token is ever generated). Evaluation is unchanged: accuracy of the answer at '='. Results in results/khop_v2.

usage: bash run.sh khop.py --configs base,loop --seed 0
"""
import argparse, json, math, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")
import numpy as np
import jax, jax.numpy as jnp
import optax

jax.config.update("jax_compilation_cache_dir", os.path.expanduser("~/vl-data/jax-cache"))
import model as M
import dense_impls

PAD, BOS, SEP, HOP, EQ, IT0 = 0, 1, 2, 3, 4, 5
POOL, NI, KTRAIN, KEVAL, ROW, VPAD = 64, 12, 8, 12, 48, 128
RES = os.path.join(HERE, "results", "khop")


def hop_targets(rows, eq):
    """(b, ROW) target per position: pi^j(q) at the j-th '>' marker, pi^k(q) at '=', -1 elsewhere."""
    b = rows.shape[0]
    tgt = -np.ones((b, ROW), np.int32)
    q = rows[:, 2 + 2 * NI]
    pi = np.zeros((b, VPAD), np.int32)
    src, dst = rows[:, 1:1 + 2 * NI:2], rows[:, 2:2 + 2 * NI:2]
    np.put_along_axis(pi, src, dst, 1)
    x = q.copy()
    for j in range(1, KEVAL + 1):
        x = pi[np.arange(b), x]
        p = 2 + 2 * NI + j                                                # j-th marker position
        on = p < eq
        tgt[on, p] = x[on]
    tgt[np.arange(b), eq] = rows[np.arange(b), eq + 1]
    return tgt


def make_batch(rng, b, ks):
    """ks: int array (b,) of hop counts. Returns rows (b, ROW) int32 and answer position (index of '=')."""
    items = np.argsort(rng.random((b, POOL)), 1)[:, :NI] + IT0          # n distinct items per sample, random cycle order
    order = np.argsort(rng.random((b, NI)), 1)                            # random order in which the edges are listed
    src = np.take_along_axis(items, order, 1)
    dst = np.take_along_axis(np.roll(items, -1, 1), order, 1)             # pi(c_i) = c_{i+1 mod n}
    qi = rng.integers(0, NI, b)
    q = items[np.arange(b), qi]
    ans = items[np.arange(b), (qi + ks) % NI]
    rows = np.zeros((b, ROW), np.int32)
    rows[:, 0] = BOS
    rows[:, 1:1 + 2 * NI:2] = src; rows[:, 2:2 + 2 * NI:2] = dst
    rows[:, 1 + 2 * NI] = SEP; rows[:, 2 + 2 * NI] = q
    eq = 3 + 2 * NI + ks                                                  # position of '='
    cols = np.arange(ROW)[None]
    rows[(cols >= 3 + 2 * NI) & (cols < eq[:, None])] = HOP
    rows[np.arange(b), eq] = EQ
    rows[np.arange(b), eq + 1] = ans
    return rows, eq


def check_batch():
    rng = np.random.default_rng(0); r, eq = make_batch(rng, 4, np.array([1, 3, 8, 12]))
    for row, e, k in zip(r, eq, [1, 3, 8, 12]):
        pi = {int(row[1 + 2 * j]): int(row[2 + 2 * j]) for j in range(NI)}
        assert sorted(pi) == sorted(pi.values()) and len(pi) == NI
        x = int(row[2 + 2 * NI])
        for _ in range(k):
            x = pi[x]
        assert row[e] == EQ and row[e + 1] == x and np.all(row[3 + 2 * NI:e] == HOP) and np.all(row[e + 2:] == PAD)
        c, x0 = 1, pi[int(row[2 + 2 * NI])]
        while x0 != int(row[2 + 2 * NI]):
            x0 = pi[x0]; c += 1
        assert c == NI  # single cycle: pi^k(q) != q for 0 < k < 12


def check_targets():
    rng = np.random.default_rng(1); ks = np.array([1, 4, 8, 12]); r, eq = make_batch(rng, 4, ks); t = hop_targets(r, eq)
    for row, e, k, tt in zip(r, eq, ks, t):
        pi = {int(row[1 + 2 * j]): int(row[2 + 2 * j]) for j in range(NI)}; x = int(row[2 + 2 * NI])
        for j in range(1, k + 1):
            x = pi[x]
            if j < k + 1 and 2 + 2 * NI + j < e:
                assert tt[2 + 2 * NI + j] == x
        assert tt[e] == row[e + 1] == x and (tt >= 0).sum() == k + 1


def run(variant, seed, a):
    cfg = M.ModelConfig(vocab_size=VPAD, d_model=128, n_heads=4, seq_len=ROW - 1, n_blocks=4)
    fixed = M.init_fixed_transforms(variant, cfg)
    params = M.init_params(seed, variant, cfg)
    sched = optax.warmup_cosine_decay_schedule(0.0, a.lr, max(1, int(0.02 * a.steps)), a.steps, 0.1 * a.lr)
    opt = optax.chain(optax.clip_by_global_norm(1.0),
                      optax.adamw(sched, b1=0.9, b2=0.95, eps=1e-8, weight_decay=0.1, mask=M.weight_decay_mask(params)),
                      *M.lr_mult_transforms(params, variant))
    st = opt.init(params)
    item_mask = jnp.zeros(VPAD, bool).at[IT0:IT0 + POOL].set(True)

    def answer_logits(p, rows, eq, n_passes=2):
        h = M.forward_logits(p, rows[:, :-1], variant, cfg, fixed, return_hidden=True, n_passes=n_passes)
        he = h[jnp.arange(rows.shape[0]), eq]                              # hidden state at '=' predicts the answer
        lg = M.DENSE[0](he, p["embed"].T).astype(jnp.float32)
        return jnp.where(item_mask, lg, -1e9)

    def loss_fn(p, rows, eq, tgt_all):
        if not a.dense_sup:
            lg = answer_logits(p, rows, eq)
            tgt = rows[jnp.arange(rows.shape[0]), eq + 1]
            return jnp.mean(jax.nn.logsumexp(lg, -1) - jnp.take_along_axis(lg, tgt[:, None], -1)[:, 0])
        h = M.forward_logits(p, rows[:, :-1], variant, cfg, fixed, return_hidden=True)
        sh = h.shape
        lg = M.DENSE[0](h.reshape(-1, sh[-1]), p["embed"].T).reshape(sh[0], sh[1], VPAD).astype(jnp.float32)
        lg = jnp.where(item_mask, lg, -1e9)
        t = tgt_all[:, :-1]; m = (t >= 0).astype(jnp.float32)
        ce = jax.nn.logsumexp(lg, -1) - jnp.take_along_axis(lg, jnp.maximum(t, 0)[..., None], -1)[..., 0]
        return jnp.sum(ce * m) / jnp.sum(m)

    @jax.jit
    def step(p, st, rows, eq, tgt_all):
        l, g = jax.value_and_grad(loss_fn)(p, rows, eq, tgt_all)
        upd, st = opt.update(g, st, p)
        return optax.apply_updates(p, upd), st, l

    evfns = {n: jax.jit(lambda p, rows, eq, n=n: jnp.argmax(answer_logits(p, rows, eq, n), -1)) for n in (2, 3, 4)}
    test = {k: make_batch(np.random.default_rng(10_000 + k), 2048, np.full(2048, k)) for k in range(1, KEVAL + 1)}

    def evaluate(p, passes):
        out = {}
        for n in passes:
            out[n] = {}
            for k, (rows, eq) in test.items():
                pred = np.concatenate([np.asarray(evfns[n](p, jnp.asarray(rows[i:i + 512]), jnp.asarray(eq[i:i + 512])))
                                       for i in range(0, 2048, 512)])
                out[n][k] = float(np.mean(pred == rows[np.arange(2048), eq + 1]))
        return out

    rng = np.random.default_rng(seed)
    name = f"{variant}_s{seed}"
    print(f"== khop {name}: {a.steps} steps x {a.batch}, lr {a.lr}", flush=True)
    t0, losses, curve = time.time(), [], []
    for s in range(a.steps):
        rows, eq = make_batch(rng, a.batch, rng.integers(1, KTRAIN + 1, a.batch))
        params, st, l = step(params, st, jnp.asarray(rows), jnp.asarray(eq), jnp.asarray(hop_targets(rows, eq)))
        if s % 250 == 0:
            losses.append((s, float(l)))
        if (s + 1) % (a.steps // 5) == 0:
            ev = evaluate(params, (2,))[2]
            curve.append(dict(step=s + 1, acc=ev))
            print(f"  step {s+1} loss {float(l):.3f} acc k1..12 " + " ".join(f"{ev[k]:.2f}" for k in range(1, KEVAL + 1))
                  + f" ({time.time()-t0:.0f}s)", flush=True)
    final = evaluate(params, (2,) if variant == "base" else (2, 3, 4))
    for n, acc in final.items():
        print(f"  final passes={n}: " + " ".join(f"{acc[k]:.2f}" for k in range(1, KEVAL + 1)), flush=True)
    res = dict(config=variant, seed=seed, dense_sup=a.dense_sup, steps=a.steps, lr=a.lr, batch=a.batch, dense=a.dense, n_items=NI, pool=POOL,
               k_train=KTRAIN, k_eval=KEVAL, acc={str(n): {str(k): v for k, v in acc.items()} for n, acc in final.items()},
               curve=curve, losses=losses, wall_s=time.time() - t0,
               gates=[{k: float(v) for k, v in g.items()} for g in params["gates"]] if "gates" in params else None,
               **M.count_params(variant, cfg))
    os.makedirs(RES, exist_ok=True)
    json.dump(res, open(os.path.join(RES, f"{name}.json"), "w"), indent=1)
    print(f"DONE khop {name} acc(k<=8, 2 passes) {np.mean([final[2][k] for k in range(1, 9)]):.3f} {res['wall_s']:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--steps", type=int, default=15000); ap.add_argument("--dense", default="mxfp8_jax")
    ap.add_argument("--cpu_smoke", action="store_true"); ap.add_argument("--dense_sup", action="store_true"); ap.add_argument("--out", default="")
    a = ap.parse_args()
    check_batch(); check_targets()
    global RES
    if a.dense_sup:
        RES = os.path.join(HERE, "results", "khop_v2")
    if a.out:
        RES = os.path.join(HERE, "results", a.out)
    if a.cpu_smoke:
        RES = os.path.join(HERE, "results", "khop_smoke")
    else:
        assert jax.devices()[0].platform == "gpu"
    M.DENSE[0] = dense_impls.get(a.dense); M.ATTN[0] = "xla"
    for v in a.configs.split(","):
        if os.path.exists(os.path.join(RES, f"{v}_s{a.seed}.json")):
            print("skip", v, flush=True); continue
        run(v, a.seed, a)


if __name__ == "__main__":
    main()
