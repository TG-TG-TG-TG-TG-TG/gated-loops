"""Re-score the saved Capo models (results/<dir>/params/*.npz) under different eval numerics, on ALL 50K people.

mxfp8 : as in training (MXFP8 dense, bf16 block compute) -> must reproduce the JSON
bf16  : BF16 dense, bf16 block compute
fp32  : FP32 dense, FP32 block compute (reference)
Writes results/<dir>/reeval.json.  usage: bash run.sh capo_reeval.py [--dir capo]
"""
import argparse, glob, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); 
import numpy as np
import jax, jax.numpy as jnp
import model as M
import dense_impls
from capo import bit_eval_arrays, VPAD, ROW, N
from capacity_data import Vocab, make_people
from capo_passes import unflatten


def fp32_dense(x, w):
    return jnp.dot(x.astype(jnp.float32), w.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST)


MODES = {"mxfp8": (dense_impls.get("mxfp8_jax"), jnp.bfloat16),
         "bf16": (dense_impls.get("bf16"), jnp.bfloat16),
         "fp32": (fp32_dense, jnp.float32)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="capo"); a = ap.parse_args()
    M.ATTN[0] = "xla"
    V = Vocab(); be = bit_eval_arrays(V, make_people(N, 0))
    cfg = M.ModelConfig(vocab_size=VPAD, d_model=128, n_heads=4, seq_len=ROW - 1, n_blocks=4)
    am, ln = jnp.asarray(be["amask"]), jnp.asarray(be["logn"])
    outp = os.path.join(HERE, "results", a.dir, "reeval.json")
    out = json.load(open(outp)) if os.path.exists(outp) else {}
    for f in sorted(glob.glob(os.path.join(HERE, "results", a.dir, "params", "*.npz"))):
        name = os.path.basename(f)[:-4]; variant = name.rsplit("_s", 1)[0]
        if name in out:
            continue
        params = unflatten(np.load(f), M.init_params(0, variant, cfg)); fixed = M.init_fixed_transforms(variant, cfg)
        res = {}
        for mode, (dense, cdt) in MODES.items():
            M.DENSE[0] = dense

            @jax.jit
            def bits_batch(p, tok, pos, att, true):
                h = M.forward_logits(p, tok, variant, cfg, fixed, compute_dtype=cdt, return_hidden=True)
                hs = h[jnp.arange(tok.shape[0]), pos - 1].astype(cdt)
                sel = M.DENSE[0](hs, p["embed"].T).astype(jnp.float32)
                sub = jnp.where(am[att], sel, -jnp.inf)
                return ln[att] + (jnp.take_along_axis(sel, true[:, None], -1)[:, 0] - jax.nn.logsumexp(sub, -1)) / math.log(2)

            nq = len(be["sent"]); tot = 0.0; bs = 8192
            for i in range(0, nq, bs):
                idx = np.arange(i, min(nq, i + bs)); idxp = np.concatenate([idx, np.zeros(bs - len(idx), int)])
                r = bits_batch(params, jnp.asarray(be["tok"][be["sent"][idxp]]), jnp.asarray(be["pos"][idxp]),
                               jnp.asarray(be["att"][idxp]), jnp.asarray(be["true"][idxp]))
                tot += float(np.asarray(r)[:len(idx)].sum())
            res[mode] = tot
        out[name] = res
        print(name, {k: f"{v:,.0f}" for k, v in res.items()}, flush=True)
        json.dump(out, open(outp, "w"), indent=1)


if __name__ == "__main__":
    main()
