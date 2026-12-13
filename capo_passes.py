"""Where is the knowledge read out? Logit-lens bits after every virtual layer of the saved Capo models.

For each saved model (results/capo/params/<cfg>_s<seed>.npz) and the first P people of the bit eval:
  stream after virtual layer k = embed + sum of the first k residual updates (from forward_logits(return_deltas=True)),
  read out with the final RMSNorm + tied head (MXFP8 like training), bits renormalised over each attribute's value set.
Also: per-block cos(D1, D2) and ||D2||/||D1|| on the bio queries. Writes results/capo/passes.json.
usage: bash run.sh capo_passes.py [--people 5000]
"""
import argparse, glob, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); 
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.15")
import numpy as np
import jax, jax.numpy as jnp
import model as M
import dense_impls
from capo import bit_eval_arrays, VPAD, ROW, N
from capacity_data import ATTRS, Vocab, make_people


def unflatten(z, like):
    flat, tdef = jax.tree_util.tree_flatten_with_path(like)
    return jax.tree_util.tree_unflatten(tdef, [jnp.asarray(z[jax.tree_util.keystr(k)]) for k, _ in flat])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--people", type=int, default=5000)
    ap.add_argument("--dir", default="capo"); ap.add_argument("--dense", default="mxfp8_jax"); a = ap.parse_args()
    M.DENSE[0] = dense_impls.get(a.dense); M.ATTN[0] = "xla"
    V = Vocab(); people = make_people(N, 0)[:a.people]
    be = bit_eval_arrays(V, people)
    cfg = M.ModelConfig(vocab_size=VPAD, d_model=128, n_heads=4, seq_len=ROW - 1, n_blocks=4)
    out = {}
    for f in sorted(glob.glob(os.path.join(HERE, "results", a.dir, "params", "*.npz"))):
        name = os.path.basename(f)[:-4]; variant = name.rsplit("_s", 1)[0]
        params = unflatten(np.load(f), M.init_params(0, variant, cfg)); fixed = M.init_fixed_transforms(variant, cfg)

        @jax.jit
        def per_layer(p, tok, pos, att, true, amask, logn):
            h, deltas = M.forward_logits(p, tok, variant, cfg, fixed, return_deltas=True, return_hidden=True)
            b = jnp.arange(tok.shape[0])
            x = p["embed"][tok].astype(jnp.float32)
            streams, cs, n1, n2 = [x[b, pos - 1]], [], [], []   # layer 0: embedding only
            for d1, d2 in deltas:
                x = x + d1; streams.append(x[b, pos - 1])
                if variant != "base":
                    x = x + d2; streams.append(x[b, pos - 1])
                    u, v = d1[b, pos - 1], d2[b, pos - 1]
                    cs.append(jnp.sum(u * v, -1) / (jnp.linalg.norm(u, axis=-1) * jnp.linalg.norm(v, axis=-1) + 1e-9))
                    n1.append(jnp.linalg.norm(u, axis=-1)); n2.append(jnp.linalg.norm(v, axis=-1))
            bits = []
            for s in streams:
                hs = M.rms_norm(s, p["g_final"], cfg.norm_eps).astype(jnp.bfloat16)
                sel = M.DENSE[0](hs, p["embed"].T).astype(jnp.float32)
                sub = jnp.where(amask[att], sel, -jnp.inf)
                bits.append(logn[att] + (jnp.take_along_axis(sel, true[:, None], -1)[:, 0] - jax.nn.logsumexp(sub, -1)) / math.log(2))
            return jnp.stack(bits), (jnp.stack(cs) if cs else jnp.zeros((0,))), (jnp.stack(n1) if n1 else None), (jnp.stack(n2) if n2 else None)

        nq = len(be["sent"]); bs = 4096
        am, ln = jnp.asarray(be["amask"]), jnp.asarray(be["logn"])
        acc_b, acc_c, acc_1, acc_2 = [], [], [], []
        for i in range(0, nq, bs):
            idx = np.arange(i, min(nq, i + bs)); idxp = np.concatenate([idx, np.zeros(bs - len(idx), int)])
            r = per_layer(params, jnp.asarray(be["tok"][be["sent"][idxp]]), jnp.asarray(be["pos"][idxp]),
                          jnp.asarray(be["att"][idxp]), jnp.asarray(be["true"][idxp]), am, ln)
            k = len(idx)
            acc_b.append(np.asarray(r[0])[:, :k])
            if variant != "base":
                acc_c.append(np.asarray(r[1])[:, :k]); acc_1.append(np.asarray(r[2])[:, :k]); acc_2.append(np.asarray(r[3])[:, :k])
        B = np.concatenate(acc_b, 1)
        res = dict(variant=variant, people=a.people, bits_per_layer=(B.sum(1) / a.people * N).tolist(),
                   bits_per_layer_by_attr={nm: (B[:, be["att"] == j].sum(1) / a.people * N).tolist() for j, (nm, _) in enumerate(ATTRS)})
        if acc_c:
            C, N1, N2 = np.concatenate(acc_c, 1), np.concatenate(acc_1, 1), np.concatenate(acc_2, 1)
            res.update(cos=C.mean(1).tolist(), norm_ratio=(N2.mean(1) / N1.mean(1)).tolist())
        out[name] = res
        print(name, "bits/layer (scaled to N):", [f"{x/1e6:.3f}M" for x in res["bits_per_layer"]],
              "cos:", [f"{x:.2f}" for x in res.get("cos", [])], flush=True)
    json.dump(out, open(os.path.join(HERE, "results", a.dir, "passes.json"), "w"))


if __name__ == "__main__":
    main()
