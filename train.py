"""Train one or more (config, seed) runs in one process (one compile per config).

usage (WSL):  bash run.sh train.py --configs loop,permute --seeds 0,1 --tokens 50e6 --lr 1.2e-3 --tag screen
              bash run.sh train.py --configs loop --seeds 0 --bench 30 [--dense bf16] [--mode activation]

Numerics: every linear layer (Wq/Wk/Wv/Wo/W1/W2 of every virtual layer, and the tied LM head) runs through
jax.nn.scaled_dot_general with the 'mxfp8' config: e4m3 operands with ue8m0 scales per 32-element block, FP32
accumulation, in the forward AND both backward GEMMs. Attention is cuDNN flash (bf16 in, fp32 softmax inside), because
JAX has no MXFP8 attention path. Master weights, AdamW state, norms, softmax and loss are fp32; residual stream fp32.
"""
import argparse, json, math, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _set_mem_fraction():
    """WSL pages past free VRAM into system RAM (16x slower) instead of OOMing: cap the allocator."""
    if "XLA_PYTHON_CLIENT_MEM_FRACTION" in os.environ:
        return
    q = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.split(",")
    tot, used = float(q[0]), float(q[1])
    os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = f"{max(0.5, (tot - used - 1024.0) / tot):.3f}"


_set_mem_fraction()
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "true")
import numpy as np
import jax, jax.numpy as jnp
import optax

jax.config.update("jax_compilation_cache_dir", os.path.expanduser("~/vl-data/jax-cache"))
import model as M
import dense_impls

TRAIN = os.path.expanduser("~/vl-data/train_1024_160M.bin")   # FineWeb-Edu sample-10BT, GPT-2 BPE, shards 000-012
VAL = os.path.expanduser("~/vl-data/val_1024_5000000.bin")     # shard 013 (disjoint documents), 4880 rows used
OOD = os.path.expanduser("~/vl-data/ood_pl_1024.bin")           # Polish Wikipedia 20231101.pl, 1952 rows
ROW = 1025
RES = os.path.join(HERE, "results")


def rows(path, n=None):
    a = np.memmap(path, np.uint16, "r").reshape(-1, ROW)
    return a if n is None else np.asarray(a[:n]).astype(np.int32)


def make_loss(variant, cfg, fixed, ce_chunk=4096, mode="folded"):
    def ce_sum(h, tgt, E):
        logits = M.DENSE[0](h, E.T).astype(jnp.float32)
        lse = jax.nn.logsumexp(logits, axis=-1)
        ll = jnp.take_along_axis(logits, tgt[:, None], axis=-1)[:, 0]
        return jnp.sum(lse - ll)

    ce_ck = jax.checkpoint(ce_sum)

    def loss_fn(params, batch):  # batch [B, T+1] int32
        inp, tgt = batch[:, :-1], batch[:, 1:]
        h = M.forward_logits(params, inp, variant, cfg, fixed, mode=mode, return_hidden=True)
        n = tgt.size
        h = h.reshape(n // ce_chunk, ce_chunk, cfg.d_model)
        t = tgt.reshape(n // ce_chunk, ce_chunk)
        tot, _ = jax.lax.scan(lambda acc, xs: (acc + ce_ck(xs[0], xs[1], params["embed"]), None),
                              jnp.zeros((), jnp.float32), (h, t))
        return tot / n

    return loss_fn


def make_opt(params, lr, steps, variant=""):
    warm = max(1, round(0.02 * steps))
    sched = optax.warmup_cosine_decay_schedule(0.0, lr, warmup_steps=warm, decay_steps=steps, end_value=0.1 * lr)
    return optax.chain(optax.clip_by_global_norm(1.0),
                       optax.adamw(sched, b1=0.9, b2=0.95, eps=1e-8, weight_decay=0.1, mask=M.weight_decay_mask(params)),
                       *M.lr_mult_transforms(params, variant))


def build(variant, cfg, fixed, accum, mode="folded"):
    loss_fn = make_loss(variant, cfg, fixed, mode=mode)
    vg = jax.value_and_grad(loss_fn)

    def step(params, opt_state, batch, opt):  # batch [accum, mb, T+1]
        def body(carry, b):
            l, g = vg(params, b)
            return (carry[0] + l, jax.tree_util.tree_map(jnp.add, carry[1], g)), None
        z = jax.tree_util.tree_map(jnp.zeros_like, params)
        (l, g), _ = jax.lax.scan(body, (jnp.zeros((), jnp.float32), z), batch)
        g = jax.tree_util.tree_map(lambda x: x / accum, g)
        gn = optax.global_norm(g)
        upd, opt_state = opt.update(g, opt_state, params)
        return optax.apply_updates(params, upd), opt_state, l / accum, gn

    return loss_fn, step


def evaluate(loss_j, params, data, mb):
    tot = 0.0
    for i in range(0, len(data), mb):
        tot += float(loss_j(params, jnp.asarray(data[i:i + mb])))
    return tot / (len(data) // mb)


def diagnostics(params, variant, cfg, fixed, val64):
    """Per physical block: mean per-token cos(Δ1, Δ2) and ||Δ2||/||Δ1|| (ratio of mean token norms) on 64 val seqs."""
    if variant in M.BASES:
        return None
    f = jax.jit(lambda p, x: M.forward_logits(p, x, variant, cfg, fixed, return_deltas=True, return_hidden=True)[1])
    cs, n1s, n2s = np.zeros(cfg.n_blocks), np.zeros(cfg.n_blocks), np.zeros(cfg.n_blocks)
    for i in range(0, 64, 16):
        dl = f(params, jnp.asarray(val64[i:i + 16, :-1]))
        for b, (d1, d2) in enumerate(dl):
            n1 = jnp.linalg.norm(d1, axis=-1); n2 = jnp.linalg.norm(d2, axis=-1)
            cs[b] += float(jnp.mean(jnp.sum(d1 * d2, -1) / (n1 * n2 + 1e-12)))
            n1s[b] += float(jnp.mean(n1)); n2s[b] += float(jnp.mean(n2))
    return dict(cos=(cs / 4).tolist(), norm_ratio=(n2s / n1s).tolist())


def count_spikes(losses, warm):
    """Spikes: loss_t - mean(prev 50) > 3 * std(prev 50), after warmup."""
    n = 0
    for t in range(max(warm, 50), len(losses)):
        w = np.asarray(losses[t - 50:t])
        if losses[t] - w.mean() > 3 * w.std():
            n += 1
    return n


def run(variant, seed, args, cfg, fixed, step_fn, loss_j, train, val, ood):
    mb, accum = args.mb, args.accum
    B = mb * accum
    steps = int(args.tokens) // (B * cfg.seq_len)
    params = M.init_params(seed, variant, cfg)
    opt = make_opt(params, args.lr, steps, variant)
    opt_state = opt.init(params)
    step_j = jax.jit(lambda p, o, b: step_fn(p, o, b, opt), donate_argnums=(0, 1))
    perm = np.random.default_rng(seed).permutation(len(train))[: steps * B]  # data order = f(seed) only
    assert steps * B <= len(train)
    eval_every = max(1, int(args.eval_every_tokens) // (B * cfg.seq_len))
    tag = f"{variant}_seed{seed}_{int(args.tokens / 1e6)}M" + (f"_{args.tag}" if args.tag else "")
    print(f"== {tag}: {steps} steps x {B} seqs, lr {args.lr}", flush=True)
    losses_dev, gns_dev, curve, times = [], [], [], []
    t_start = time.time()
    t_win, win_tok_s = time.perf_counter(), []
    batch = jnp.asarray(np.asarray(train[np.sort(perm[0:B])]).astype(np.int32).reshape(accum, mb, ROW))
    for s in range(steps):
        t0 = time.perf_counter()
        params, opt_state, l, gn = step_j(params, opt_state, batch)
        if s + 1 < steps:  # prefetch next batch while the step runs
            idx = perm[(s + 1) * B:(s + 2) * B]
            batch = jnp.asarray(np.asarray(train[np.sort(idx)]).astype(np.int32)[np.argsort(np.argsort(idx))].reshape(accum, mb, ROW))
        losses_dev.append(l); gns_dev.append(gn)
        if args.bench and s >= 1:
            jax.block_until_ready(l); times.append(time.perf_counter() - t0)
        if (s + 1) % eval_every == 0 or s + 1 == steps:
            jax.block_until_ready(l)
            n_win = (s + 1) - (len(win_tok_s) * eval_every)
            win_tok_s.append(n_win * B * cfg.seq_len / (time.perf_counter() - t_win))  # train-only, eval excluded
            vl = evaluate(loss_j, params, val[: args.val_sub], 16)
            tl = float(np.mean([float(x) for x in losses_dev[-eval_every:]]))
            curve.append(dict(step=s + 1, tokens=(s + 1) * B * cfg.seq_len, val_sub=vl, train=tl, t=time.time() - t_start))
            print(f"  step {s+1}/{steps} train {tl:.4f} val1M {vl:.4f} ({time.time()-t_start:.0f}s)", flush=True)
            t_win = time.perf_counter()
            if not math.isfinite(tl):
                break
        if args.bench and s + 1 >= args.bench:
            break
    losses = [float(x) for x in losses_dev]; gns = [float(x) for x in gns_dev]
    wall = time.time() - t_start
    mem = (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 2**30
    if args.bench:
        med = float(np.median(times[3:]))
        out = dict(variant=variant, mode=args.mode, dense=args.dense, mb=mb, step_s=med, tok_s=B * cfg.seq_len / med, peak_gb=mem,
                   loss_first=losses[0], loss_last=losses[-1])
        print("BENCH", json.dumps(out), flush=True)
        with open(os.path.join(RES, "bench.jsonl"), "a") as fh:
            fh.write(json.dumps(out) + "\n")
        return
    # steady-state step time from the curve timestamps excludes eval time only approximately -> use train-only timing
    res = dict(config=variant, seed=seed, tokens=steps * B * cfg.seq_len, steps=steps, lr=args.lr, batch=B, mb=mb,
               dense=args.dense, attn="cudnn-bf16", curve=curve, train_loss=losses, grad_norm=gns,
               grad_norm_stats=dict(median=float(np.median(gns)), max=float(np.max(gns)), p99=float(np.percentile(gns, 99))),
               spikes=count_spikes(losses, max(1, round(0.02 * steps))), wall_s=wall, peak_gb=mem,
               tok_s=float(np.median(win_tok_s[1:] if len(win_tok_s) > 2 else win_tok_s)), tok_s_windows=win_tok_s,
               diverged=not all(math.isfinite(x) for x in losses))
    if res["diverged"]:
        print("DIVERGED", tag, flush=True)
    else:
        res["val_full"] = evaluate(loss_j, params, val, 16)
        res["ood_pl"] = evaluate(loss_j, params, ood, 16)
        res["diag"] = diagnostics(params, variant, cfg, fixed, val[:64])
    res.update(M.count_params(variant, cfg))
    if "scales" in params:  # how far the learned row/column scales moved from 1
        dv = [float(jnp.max(jnp.abs(x - 1.0))) for x in jax.tree_util.tree_leaves(params["scales"])]
        ms = [float(jnp.mean(jnp.abs(x - 1.0))) for x in jax.tree_util.tree_leaves(params["scales"])]
        res["scale_dev"] = dict(max=max(dv), mean=float(np.mean(ms)))
    if "gates" in params:  # learned pass-2 gates (start at 0)
        res["gates"] = [{k: float(v) for k, v in g.items()} for g in params["gates"]]
    res["fwd_flops_per_token"] = M.analytical_fwd_flops_per_token(variant, cfg, "folded")
    res["fwd_flops_per_token_activation"] = M.analytical_fwd_flops_per_token(variant, cfg, "activation")
    res["opt_state_bytes"] = int(sum(x.nbytes for x in jax.tree_util.tree_leaves(opt_state)))
    print(f"DONE {tag} val {res.get('val_full')} ood {res.get('ood_pl')} spikes {res['spikes']} wall {wall:.0f}s", flush=True)
    with open(os.path.join(RES, tag + ".json"), "w") as fh:
        json.dump(res, fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", required=True)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--tokens", type=float, default=50e6)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--mb", type=int, default=16)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--dense", default="mxfp8_jax")
    ap.add_argument("--mode", default="folded")
    ap.add_argument("--bench", type=int, default=0)
    ap.add_argument("--eval_every_tokens", type=float, default=5e6)
    ap.add_argument("--val_sub", type=int, default=976)   # 999,424 tokens
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    assert jax.devices()[0].platform == "gpu", jax.devices()
    M.DENSE[0] = dense_impls.get(args.dense)
    M.ATTN[0] = "cudnn"
    cfg = M.ModelConfig()
    os.makedirs(RES, exist_ok=True)
    train = rows(TRAIN)
    val = rows(VAL, 4880)
    ood = rows(OOD, 1952)
    for variant in args.configs.split(","):
        fixed = M.init_fixed_transforms(variant, cfg)
        loss_fn, step_fn = build(variant, cfg, fixed, args.accum, args.mode)
        loss_j = jax.jit(loss_fn)
        for seed in [int(s) for s in args.seeds.split(",")]:
            tag = f"{variant}_seed{seed}_{int(args.tokens / 1e6)}M" + (f"_{args.tag}" if args.tag else "")
            if not args.bench and os.path.exists(os.path.join(RES, tag + ".json")):
                print("skip (done)", tag, flush=True); continue
            run(variant, seed, args, cfg, fixed, step_fn, loss_j, train, val, ood)


if __name__ == "__main__":
    main()
