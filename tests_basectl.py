"""Tests for the base controls (2026-12-11): base_init12, base_gate1. Appends to results/tests_gates.txt.
usage: bash run.sh tests_basectl.py"""
import math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.6")
import jax, jax.numpy as jnp, optax
jax.config.update("jax_default_matmul_precision", "highest")
import model as M
cfg = M.ModelConfig(seq_len=64); L = []
def log(ok, msg): s = f"[{'PASS' if ok else 'FAIL'}] {msg}"; print(s, flush=True); L.append(s)
leaves = lambda p: jax.tree_util.tree_leaves(p)
nparam = lambda p: sum(x.size for x in leaves(p))
tok = jax.random.randint(jax.random.PRNGKey(3), (2, 64), 0, 50257)
pb, pi, pg = (M.init_params(4, v, cfg) for v in ("base", "base_init12", "base_gate1"))
fw = lambda p, v: M.forward_logits(p, tok, v, cfg, None, compute_dtype=jnp.float32)

# 1. base_init12: same draws as base; Wo and W2 exactly 1/sqrt(2) of base's, every other tensor identical, same param count
r = math.sqrt(6 / 12); ok = nparam(pi) == nparam(pb); worst_o = worst_rest = 0.0
for bb, bi in zip(pb["blocks"], pi["blocks"]):
    for k in bb:
        d = float(jnp.max(jnp.abs(bi[k] - bb[k] * (r if k in ("Wo", "W2") else 1.0))))
        if k in ("Wo", "W2"): worst_o = max(worst_o, d)
        else: worst_rest = max(worst_rest, d)
ok = ok and worst_o < 1e-6 * 0.02 and worst_rest == 0.0 and float(jnp.max(jnp.abs(pi["embed"] - pb["embed"]))) == 0.0
log(ok, f"base_init12 = base with Wo,W2 x 1/sqrt2 (max err {worst_o:.1e}), rest identical ({worst_rest}), params {nparam(pi):,} = {nparam(pb):,}")

# 2. base_gate1 at init (gates = 1) == base exactly; changing a gate changes the logits; +12 params
pg_w = {**pg, "blocks": pb["blocks"], "embed": pb["embed"]}
d0 = float(jnp.max(jnp.abs(fw(pg_w, "base_gate1") - fw(pb, "base"))))
pg2 = {**pg_w, "gates": [{"attn": jnp.float32(0.5), "mlp": jnp.float32(1.5)} for _ in pg["gates"]]}
d1 = float(jnp.max(jnp.abs(fw(pg2, "base_gate1") - fw(pb, "base"))))
log(d0 == 0.0 and d1 > 1e-3 and nparam(pg) == nparam(pb) + 12, f"base_gate1 gates=1 == base (diff {d0}); gates changed -> diff {d1:.3f}; params {nparam(pg):,} = base + 12")

# 3. gate gradient non-zero; 30x LR on gates only; no weight decay on gates
loss = lambda p: jnp.mean(jax.nn.log_softmax(M.forward_logits(p, tok[:, :-1], "base_gate1", cfg, None, compute_dtype=jnp.float32))[..., 0])
g = jax.grad(loss)(pg)
gmin = min(abs(float(x)) for gg in g["gates"] for x in gg.values())
tx = optax.chain(optax.adamw(1e-3, weight_decay=0.1, mask=M.weight_decay_mask(pg)), *M.lr_mult_transforms(pg, "base_gate1"))
u, _ = tx.update(g, tx.init(pg), pg)
tx1 = optax.chain(optax.adamw(1e-3, weight_decay=0.1, mask=M.weight_decay_mask(pg)))
u1, _ = tx1.update(g, tx1.init(pg), pg)
rat = [float(a / b) for ga, gb in zip(u["gates"], u1["gates"]) for a, b in zip(ga.values(), gb.values())]
same = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(leaves(u["blocks"]), leaves(u1["blocks"])))
log(gmin > 0 and all(abs(x - 30) < 1e-4 for x in rat) and same == 0.0, f"base_gate1: min |grad gate| {gmin:.1e}; gate update ratio {min(rat):.4f}-{max(rat):.4f}; block updates identical ({same})")
wd = M.weight_decay_mask(pg); log(not any(leaves(wd["gates"])), "base_gate1: gates excluded from weight decay")
open(os.path.join(HERE, "results", "tests_gates.txt"), "a", encoding="utf8").write("\n".join(L) + "\n")
