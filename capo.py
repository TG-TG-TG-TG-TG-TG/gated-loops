"""Capo-style knowledge-capacity test (Allen-Zhu & Li, Physics of LMs Part 3.3, "insufficient training": 100 exposures).

Data: the bioS stream of capacity_data.py: N = 50,000 synthetic people, 8 independent uniform
attributes (53.16 bits/person, 2,658,117 bits in total), each person's bio seen E = 100 times with random template
variants and sentence order, one bio per 64-token row, single-token-per-word vocabulary (3,050 -> padded to 3,072).
Cached streams ~/vl-data/bio_N50000_E100_s{seed}.u16 (seed sets the exposure order; people are fixed, seed 0).
Bits: for every person and attribute, the model's probability of the true value on the canonical sentence,
renormalised over that attribute's value set: bits = sum(log2|S| + log2 p_renorm). 0 = knows nothing, 2.66M = all.

Model: virtual_layers model.py at d=128, 4 heads (head dim 32), 4 physical blocks (8 virtual layers except base = 4),
MLP 4d GELU, tied head. All linear layers + LM head in MXFP8 (fwd + both bwd); attention at T=63 is the XLA path
(materialised causal softmax in fp32; cuDNN flash needs longer sequences); everything else as in the main runs. AdamW lr 2e-3 (tuned for this size in earlier work), wd 0.1,
batch 512 rows, 1% warmup then cosine to 10%.

usage: bash run.sh capo.py --configs loop,base --seed 0 [--bench 30]
"""
import argparse, json, math, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.55")
import numpy as np
import jax, jax.numpy as jnp
import optax

jax.config.update("jax_compilation_cache_dir", os.path.expanduser("~/vl-data/jax-cache"))
import model as M
import dense_impls
from capacity_data import ATTRS, SENTENCES, N_FIRST, N_MIDDLE, N_LAST, Vocab, bit_queries, bits_per_person, make_people
SENT_KEYS = list(SENTENCES)
N0 = N_FIRST * N_MIDDLE * N_LAST

ROW, N, E = 64, 50_000, 100
DATA = os.path.expanduser("~/vl-data")
RES = os.path.join(HERE, "results", "capo")
VPAD = 3072


def bit_eval_arrays(V, people):
    qs = bit_queries(V, people)
    aidx = {a: i for i, (a, _) in enumerate(ATTRS)}
    seqs, rows, pos, att, true = {}, [], [], [], []
    for toks, p, a in qs:
        k = id(toks)
        if k not in seqs:
            seqs[k] = len(seqs); rows.append(toks)
        pos.append(p); att.append(aidx[a]); true.append(toks[p])
    L = 32  # canonical sentences are <= 13 tokens; pad to 32 so B*L is a multiple of 32 (MXFP8 blocks)
    assert max(len(r) for r in rows) <= L
    tok = np.zeros((len(rows), L), np.int32)
    for i, r in enumerate(rows):
        tok[i, :len(r)] = r
    sent = np.array([seqs[id(t)] for t, _, _ in qs], np.int32)
    amask = np.zeros((len(ATTRS), VPAD), bool)
    for i, (a, _) in enumerate(ATTRS):
        amask[i, V.attr_ids[a]] = True
    return dict(tok=tok, sent=sent, pos=np.array(pos, np.int32), att=np.array(att, np.int32),
                true=np.array(true, np.int32), amask=amask, logn=np.array([math.log2(k) for _, k in ATTRS], np.float32))


def run(variant, seed, a, V, be, stream):
    cfg = M.ModelConfig(vocab_size=VPAD, d_model=128, n_heads=4, seq_len=ROW - 1, n_blocks=4)
    fixed = M.init_fixed_transforms(variant, cfg)
    params = M.init_params(seed, variant, cfg)
    steps = len(stream) // a.batch
    warm = max(1, int(0.01 * steps))
    sched = optax.warmup_cosine_decay_schedule(0.0, a.lr, warm, steps, 0.1 * a.lr)
    opt = optax.chain(optax.clip_by_global_norm(1.0),
                      optax.adamw(sched, b1=0.9, b2=0.95, eps=1e-8, weight_decay=0.1, mask=M.weight_decay_mask(params)),
                      *M.lr_mult_transforms(params, variant))
    st = opt.init(params)

    def hidden(p, x):
        return M.forward_logits(p, x, variant, cfg, fixed, return_hidden=True)

    def logits(p, h):
        sh = h.shape
        return M.DENSE[0](h.reshape(-1, sh[-1]), p["embed"].T).reshape(*sh[:-1], VPAD).astype(jnp.float32)

    def loss_fn(p, rows):
        inp, tgt = rows[:, :-1], rows[:, 1:]
        lg = logits(p, hidden(p, inp))
        ce = jax.nn.logsumexp(lg, -1) - jnp.take_along_axis(lg, tgt[..., None], -1)[..., 0]
        m = (tgt != 0).astype(jnp.float32)
        return jnp.sum(ce * m) / (rows.shape[0] * (ROW - 1))

    def step(p, st, rows):
        l, g = jax.value_and_grad(loss_fn)(p, rows)
        upd, st = opt.update(g, st, p)
        return optax.apply_updates(p, upd), st, l

    step_j = jax.jit(step, donate_argnums=(0, 1))

    @jax.jit
    def bits_batch(p, tok, pos, att, true, amask, logn):
        h = hidden(p, tok)
        sel = logits(p, h[jnp.arange(tok.shape[0]), pos - 1][:, None, :])[:, 0]
        sub = jnp.where(amask[att], sel, -jnp.inf)
        return logn[att] + (jnp.take_along_axis(sel, true[:, None], -1)[:, 0] - jax.nn.logsumexp(sub, -1)) / math.log(2)

    def bio_bits(p):
        nq = len(be["sent"]); out = np.zeros(nq); bs = 8192
        am, ln = jnp.asarray(be["amask"]), jnp.asarray(be["logn"])
        for i in range(0, nq, bs):
            idx = np.arange(i, min(nq, i + bs)); idxp = np.concatenate([idx, np.zeros(bs - len(idx), int)])
            r = bits_batch(p, jnp.asarray(be["tok"][be["sent"][idxp]]), jnp.asarray(be["pos"][idxp]),
                           jnp.asarray(be["att"][idxp]), jnp.asarray(be["true"][idxp]), am, ln)
            out[i:i + len(idx)] = np.asarray(r)[:len(idx)]
        per = {nm: float(out[be["att"] == k].sum()) for k, (nm, _) in enumerate(ATTRS)}
        per["total"] = float(out.sum())
        return per

    @jax.jit
    def extra_batch(p, tok, pos, true, logn_q):
        # Allen-Zhu Def. 4.3 style: full-vocabulary probability of the value (no renormalisation over the value set),
        # and the NLL of the 3 name tokens right after <bos> (positions 1..3), both from the same forward pass.
        lg = logits(p, hidden(p, tok))                                    # (B, L, V)
        lsm = jax.nn.log_softmax(lg, -1)
        b = jnp.arange(tok.shape[0])
        full = logn_q + lsm[b, pos - 1, true] / math.log(2)
        nm = -(lsm[b, 0, tok[:, 1]] + lsm[b, 1, tok[:, 2]] + lsm[b, 2, tok[:, 3]])
        return full, nm

    def extra_bits(p):
        """Full-vocab attribute bits (sum over all queries) and name bits N*log2(N0) - sum NLL(name)/ln2, the name read on
        each person's first canonical sentence. Max name bits = N*log2(N0/N)."""
        nq = len(be["sent"]); full = np.zeros(nq); bs = 2048
        logn_q = be["logn"][be["att"]]
        for i in range(0, nq, bs):
            idx = np.arange(i, min(nq, i + bs)); idxp = np.concatenate([idx, np.zeros(bs - len(idx), int)])
            f, _ = extra_batch(p, jnp.asarray(be["tok"][be["sent"][idxp]]), jnp.asarray(be["pos"][idxp]),
                               jnp.asarray(be["true"][idxp]), jnp.asarray(logn_q[idxp]))
            out = np.asarray(f)[:len(idx)]; full[i:i + len(idx)] = out
        first_rows = np.unique(be["sent"])[::len(SENT_KEYS)]              # sentence rows are person-major, 6 per person
        assert len(first_rows) == N
        nll = np.zeros(N)
        for i in range(0, N, bs):
            r = first_rows[i:i + bs]; rp = np.concatenate([r, np.zeros(bs - len(r), int)])
            _, nm = extra_batch(p, jnp.asarray(be["tok"][rp]), jnp.ones(bs, jnp.int32), jnp.zeros(bs, jnp.int32),
                                jnp.zeros(bs, jnp.float32))
            nll[i:i + len(r)] = np.asarray(nm)[:len(r)]
        return dict(full_vocab_attr_bits=float(full.sum()), name_bits=float(N * math.log2(N0) - nll.sum() / math.log(2)),
                    name_bits_max=float(N * math.log2(N0 / N)), name_nll_mean=float(nll.mean()))

    name = f"{variant}_s{seed}"
    print(f"== capo {name}: {steps} steps x {a.batch} rows, lr {a.lr}", flush=True)
    evals, losses, t0 = [], [], time.time()
    ev_at = set(int(round(steps * f)) for f in (0.25, 0.5, 0.75)) | {steps}
    nxt = jnp.asarray(np.asarray(stream[0:a.batch]).astype(np.int32))
    try:  # exact memory of one compiled training step (XLA buffer assignment), independent of eval batches
        ma = step_j.lower(params, st, nxt).compile().memory_analysis()
        mem = dict(arg_bytes=int(ma.argument_size_in_bytes), out_bytes=int(ma.output_size_in_bytes),
                   temp_bytes=int(ma.temp_size_in_bytes), alias_bytes=int(ma.alias_size_in_bytes))
        mem["step_total_bytes"] = mem["arg_bytes"] + mem["out_bytes"] + mem["temp_bytes"] - mem["alias_bytes"]
        print("  step memory (XLA):", {k: f"{v/2**20:.1f}MiB" for k, v in mem.items()}, flush=True)
    except Exception as e:
        mem = dict(error=repr(e)[:200]); print("  memory analysis failed:", mem["error"], flush=True)
    tt = []
    b0 = bio_bits(params)
    evals.append(dict(step=0, exposures=0.0, bits=b0, t=0.0))
    print(f"  step 0 bits {b0['total']:,.1f} (init; should be ~0)", flush=True)
    for s in range(steps):
        t1 = time.perf_counter()
        params, st, l = step_j(params, st, nxt)
        if s + 1 < steps:
            nxt = jnp.asarray(np.asarray(stream[(s + 1) * a.batch:(s + 2) * a.batch]).astype(np.int32))
        if s % 100 == 0:
            losses.append((s, float(l)))
        if a.bench and s >= 2:
            jax.block_until_ready(l); tt.append(time.perf_counter() - t1)
            if s >= a.bench:
                med = float(np.median(tt[3:]))
                print("CAPOBENCH", json.dumps(dict(variant=variant, step_s=med, tok_s=a.batch * ROW / med, est_min=steps * med / 60)), flush=True)
                return
        if (s + 1) in ev_at:
            b = bio_bits(params)
            evals.append(dict(step=s + 1, exposures=E * (s + 1) / steps, bits=b, t=time.time() - t0))
            print(f"  step {s+1}/{steps} loss {float(l):.4f} bits {b['total']:,.0f} ({time.time()-t0:.0f}s)", flush=True)
    try:
        extra = extra_bits(params)
        print("  extra (Allen-Zhu style):", json.dumps({k: round(v) for k, v in extra.items()}), flush=True)
    except Exception as e:  # never lose a run to the secondary metric
        extra = dict(error=repr(e)[:300]); print("  extra bits failed:", extra["error"], flush=True)
    try:  # keep the small (1-2M param) model for the per-pass analysis
        os.makedirs(os.path.join(RES, "params"), exist_ok=True)
        flat, _ = jax.tree_util.tree_flatten_with_path(params)
        np.savez(os.path.join(RES, "params", f"{variant}_s{seed}.npz"),
                 **{jax.tree_util.keystr(k): np.asarray(v) for k, v in flat})
    except Exception as e:
        print("  param save failed:", repr(e)[:200], flush=True)
    pc = M.count_params(variant, cfg)
    scale_dev = None
    if "scales" in params:
        scale_dev = dict(max=max(float(jnp.max(jnp.abs(x - 1.0))) for x in jax.tree_util.tree_leaves(params["scales"])),
                         mean=float(np.mean([float(jnp.mean(jnp.abs(x - 1.0))) for x in jax.tree_util.tree_leaves(params["scales"])])))
    final = evals[-1]["bits"]["total"]
    res = dict(config=variant, seed=seed, scale_dev=scale_dev, gates=[{k: float(v) for k, v in g.items()} for g in params["gates"]] if "gates" in params else None, dense=a.dense, mem=mem, peak_bytes=jax.devices()[0].memory_stats().get("peak_bytes_in_use"), steps=steps, lr=a.lr, batch=a.batch, N=N, E=E, max_bits=N * bits_per_person(),
               bits=final, per_attr=evals[-1]["bits"], extra=extra, evals=evals, losses=losses, wall_s=time.time() - t0, **pc,
               d=128, n_blocks=4, vocab=VPAD, emb_params=VPAD * 128,
               bits_per_trainable=final / pc["trainable_params"], bits_per_block_param=final / pc["trainable_block_params"])
    os.makedirs(RES, exist_ok=True)
    json.dump(res, open(os.path.join(RES, name + ".json"), "w"))
    print(f"DONE capo {name} bits {final:,.0f} ({100*final/res['max_bits']:.1f}% of max) "
          f"{res['bits_per_trainable']:.3f} bits/trainable param, {res['bits_per_block_param']:.3f} bits/block param, {res['wall_s']:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--bench", type=int, default=0)
    ap.add_argument("--dense", default="mxfp8_jax")
    ap.add_argument("--out", default="capo", help="results subfolder (e.g. capo_bf16)")
    a = ap.parse_args()
    global RES
    RES = os.path.join(HERE, "results", a.out)
    assert jax.devices()[0].platform == "gpu"
    M.DENSE[0] = dense_impls.get(a.dense); M.ATTN[0] = "xla"
    V = Vocab(); assert len(V) <= VPAD, len(V)
    people = make_people(N, 0)
    be = bit_eval_arrays(V, people)
    stream = np.load(os.path.join(DATA, f"bio_N{N}_E{E}_s{a.seed}.u16"), mmap_mode="r")
    assert stream.shape == (N * E, ROW), stream.shape
    for v in a.configs.split(","):
        if not a.bench and os.path.exists(os.path.join(RES, f"{v}_s{a.seed}.json")):
            print("skip", v, flush=True); continue
        run(v, a.seed, a, V, be, stream)


if __name__ == "__main__":
    main()
