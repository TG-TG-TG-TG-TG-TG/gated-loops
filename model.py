"""Model definitions, second-pass transforms, and FLOP/param accounting for virtual_layers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

def ref_dense(x, w):
    """Reference matmul in the activation dtype (fp32 for the exactness tests)."""
    return jnp.dot(x, w.astype(x.dtype), precision=jax.lax.Precision.HIGHEST)


# Pluggable linear layer and attention backend (set by train.py / tests.py):
#   DENSE[0] = dense_impls.mxfp8_jax for every training run (fwd + dgrad + wgrad in MXFP8, e4m3 + ue8m0/32 scales)
#   ATTN[0]  = "cudnn" (flash, bf16) on GPU, "xla" (materialised fp32 softmax) for the CPU/fp32 tests
DENSE = [ref_dense]
ATTN = ["xla"]

ALL_CONFIGS = (
    "base",
    "untied",
    "loop",
    "scale",
    "permute",
    "rotate_h",
    "rotate_q",
    # batch 1 (2026-12-10 evening)
    "sign",        # R = diag(+-1): reads/writes through random sign changes (exact under MXFP8)
    "roth_attn",   # rotate-H second pass for the attention sub-block only, MLP looped
    "roth_mlp",    # rotate-H second pass for the MLP sub-block only, attention looped
    "loop_mup",    # loop with Loop-muP scaling: residual branches x 1/N (N=2), init depth factor from L = n_blocks
    "scale_fast",  # scale with 30x learning rate on the a/b vectors (SCALE_LR_MULT)
    # batch 2 (2026-12-11)
    "gate_loop",   # loop whose pass-2 attention/MLP outputs are multiplied by learned scalars that start at 0 (30x LR)
    "gate_roth",   # rotate_h with the same learned pass-2 gates
    # controls for gate_loop (2026-12-11): which of zero-init / 30x LR matters
    "gate_loop_lr1",  # gates start at 0, normal LR (1x)
    "gate1_loop",     # gates start at 1 (== loop at init), 30x LR
    # 2026-12-11 evening: controls for gate_loop vs base
    "base_init12",    # base (6 layers, one pass) with output projections initialised as for 12 virtual layers
    "base_gate1",     # base with learned scalars on each block's attention/MLP outputs, start at 1, 30x LR
)

GATED = {"gate_loop": "loop", "gate_roth": "rotate_h", "gate_loop_lr1": "loop", "gate1_loop": "loop"}
GATE_INIT = {"gate1_loop": 1.0, "base_gate1": 1.0}   # gated variant -> the ungated second pass it uses

FOLD_SIGNS = ("rotate_h", "sign", "roth_attn", "roth_mlp", "gate_roth")   # variants that use per-block random signs
SCALE_LR_MULT = {"scale_fast": 30.0, "gate_loop": 30.0, "gate_roth": 30.0, "gate1_loop": 30.0, "base_gate1": 30.0}
BASES = ("base", "base_init12", "base_gate1")   # one pass per block   # x LR on params["scales"] / params["gates"]
RES_MULT = {"loop_mup": 0.5}


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 50304
    d_model: int = 512
    n_heads: int = 8
    seq_len: int = 1024
    n_blocks: int = 6
    mlp_mult: int = 4
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def d_mlp(self) -> int:
        return self.d_model * self.mlp_mult


def num_virtual_layers(variant: str, cfg: ModelConfig) -> int:
    return cfg.n_blocks if variant in BASES else 2 * cfg.n_blocks


def _init_block(key: jax.Array, cfg: ModelConfig, n_virtual: int) -> dict[str, jax.Array]:
    d = cfg.d_model
    d_mlp = cfg.d_mlp
    out_scale = 0.02 / math.sqrt(2.0 * n_virtual)
    keys = jax.random.split(key, 6)
    return {
        "Wq": jax.random.normal(keys[0], (d, d), jnp.float32) * 0.02,
        "Wk": jax.random.normal(keys[1], (d, d), jnp.float32) * 0.02,
        "Wv": jax.random.normal(keys[2], (d, d), jnp.float32) * 0.02,
        "Wo": jax.random.normal(keys[3], (d, d), jnp.float32) * out_scale,
        "W1": jax.random.normal(keys[4], (d, d_mlp), jnp.float32) * 0.02,
        "W2": jax.random.normal(keys[5], (d_mlp, d), jnp.float32) * out_scale,
    }


def _init_norm_pair(d: int) -> dict[str, jax.Array]:
    return {
        "g_attn": jnp.ones((d,), dtype=jnp.float32),
        "g_mlp": jnp.ones((d,), dtype=jnp.float32),
    }


def _init_scale_block(cfg: ModelConfig) -> dict[str, jax.Array]:
    d = cfg.d_model
    d_mlp = cfg.d_mlp
    shapes = {
        "Wq": (d, d),
        "Wk": (d, d),
        "Wv": (d, d),
        "Wo": (d, d),
        "W1": (d, d_mlp),
        "W2": (d_mlp, d),
    }
    scales: dict[str, jax.Array] = {}
    for name, (r, c) in shapes.items():
        scales[f"a_{name}"] = jnp.ones((r,), dtype=jnp.float32)
        scales[f"b_{name}"] = jnp.ones((c,), dtype=jnp.float32)
    return scales


def init_params(seed: int, variant: str, cfg: ModelConfig = ModelConfig()) -> dict[str, Any]:
    if variant not in ALL_CONFIGS:
        raise ValueError(f"Unknown variant: {variant}")

    n_virtual = cfg.n_blocks if variant == "loop_mup" else 2 * cfg.n_blocks if variant == "base_init12" else num_virtual_layers(variant, cfg)
    key = jax.random.PRNGKey(seed)
    key, emb_key = jax.random.split(key)

    params: dict[str, Any] = {
        "embed": jax.random.normal(emb_key, (cfg.vocab_size, cfg.d_model), jnp.float32) * 0.02,
        "g_final": jnp.ones((cfg.d_model,), dtype=jnp.float32),
        "blocks": [],
        "norms_pass1": [_init_norm_pair(cfg.d_model) for _ in range(cfg.n_blocks)],
    }

    for _ in range(cfg.n_blocks):
        key, blk_key = jax.random.split(key)
        params["blocks"].append(_init_block(blk_key, cfg, n_virtual))

    if variant not in BASES:
        params["norms_pass2"] = [_init_norm_pair(cfg.d_model) for _ in range(cfg.n_blocks)]

    if variant == "untied":
        params["blocks_pass2"] = []
        for _ in range(cfg.n_blocks):
            key, blk_key = jax.random.split(key)
            params["blocks_pass2"].append(_init_block(blk_key, cfg, n_virtual))
    elif variant in ("scale", "scale_fast"):
        params["scales"] = [_init_scale_block(cfg) for _ in range(cfg.n_blocks)]
    elif variant in GATED or variant == "base_gate1":
        g0 = GATE_INIT.get(variant, 0.0)
        params["gates"] = [{"attn": jnp.full((), g0, jnp.float32), "mlp": jnp.full((), g0, jnp.float32)} for _ in range(cfg.n_blocks)]

    return params


def init_fixed_transforms(variant: str, cfg: ModelConfig = ModelConfig()) -> dict[str, Any] | None:
    """Deterministic per-block transforms from seed 1234 + block_idx, independent of run seed."""
    if variant not in ("permute", "rotate_q") + FOLD_SIGNS:
        return None

    d = cfg.d_model
    transforms: list[dict[str, jax.Array]] = []
    for i in range(cfg.n_blocks):
        rng = np.random.default_rng(1234 + i)
        if variant == "permute":
            perm = rng.permutation(d).astype(np.int32)
            inv_perm = np.argsort(perm).astype(np.int32)
            transforms.append({
                "perm": jnp.asarray(perm),
                "inv_perm": jnp.asarray(inv_perm),
            })
        elif variant in FOLD_SIGNS:
            signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=d)
            transforms.append({"signs": jnp.asarray(signs)})
        elif variant == "rotate_q":
            g = rng.standard_normal((d, d))
            q, _ = np.linalg.qr(g)
            transforms.append({"Q": jnp.asarray(q.astype(np.float32))})
    return {"blocks": transforms}


def weight_decay_mask(params: dict[str, Any]) -> dict[str, Any]:
    """True only for 2D projection matrices inside blocks and blocks_pass2."""
    def _block_mask(blk: dict[str, jax.Array]) -> dict[str, bool]:
        return {k: True for k in blk}

    def _norm_mask(norm: dict[str, jax.Array]) -> dict[str, bool]:
        return {k: False for k in norm}

    mask: dict[str, Any] = {
        "embed": False,
        "g_final": False,
        "blocks": [_block_mask(b) for b in params["blocks"]],
        "norms_pass1": [_norm_mask(n) for n in params["norms_pass1"]],
    }
    if "norms_pass2" in params:
        mask["norms_pass2"] = [_norm_mask(n) for n in params["norms_pass2"]]
    if "blocks_pass2" in params:
        mask["blocks_pass2"] = [_block_mask(b) for b in params["blocks_pass2"]]
    if "scales" in params:
        mask["scales"] = [{k: False for k in s} for s in params["scales"]]
    if "gates" in params:
        mask["gates"] = [{k: False for k in g} for g in params["gates"]]
    return mask


def lr_mult_transforms(params: dict[str, Any], variant: str) -> list:
    """Optax transforms appended AFTER adamw: multiply the update of the scale vectors by SCALE_LR_MULT[variant].
    The scales have no weight decay, so this is exactly a per-group learning-rate multiplier."""
    import optax
    f = SCALE_LR_MULT.get(variant)
    keys = [k for k in ("scales", "gates") if k in params]
    if not f or not keys:
        return []
    mask = jax.tree_util.tree_map(lambda _: False, params)
    for k in keys:
        mask[k] = jax.tree_util.tree_map(lambda _: True, params[k])
    return [optax.masked(optax.scale(f), mask)]


def fwht(x: jax.Array, axis: int = -1) -> jax.Array:
    """Normalized fast Walsh-Hadamard transform along `axis` (power-of-2 length)."""
    n = x.shape[axis]
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(f"FWHT requires power-of-2 length, got {n}")
    stages = n.bit_length() - 1
    orig_dtype = x.dtype
    y = jnp.moveaxis(x, axis, -1).astype(jnp.float32)
    lead_shape = y.shape[:-1]

    stride = 1
    for _ in range(stages):
        y = y.reshape(*lead_shape, n // (2 * stride), 2, stride)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = jnp.stack([a + b, a - b], axis=-2).reshape(*lead_shape, n)
        stride *= 2

    y = y / math.sqrt(n)
    return jnp.moveaxis(y, -1, axis).astype(orig_dtype)


def rms_norm(x: jax.Array, gain: jax.Array | None, eps: float = 1e-6) -> jax.Array:
    x_f32 = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    y = x_f32 * inv_rms
    if gain is not None:
        y = y * gain.astype(jnp.float32)
    return y


def _rope_freqs(seq_len: int, head_dim: int, theta: float) -> tuple[jax.Array, jax.Array]:
    inv_freq = 1.0 / (theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim))
    pos = jnp.arange(seq_len, dtype=jnp.float32)
    angles = pos[:, None] * inv_freq[None, :]
    cos = jnp.cos(angles)[None, :, None, :]  # (1, T, 1, head_dim/2)
    sin = jnp.sin(angles)[None, :, None, :]
    return cos, sin


def apply_rope(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    """Apply rotary position embeddings in fp32 on (B, T, H, head_dim)."""
    x_f32 = x.astype(jnp.float32)
    x1 = x_f32[..., ::2]
    x2 = x_f32[..., 1::2]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    out = jnp.stack([y1, y2], axis=-1).reshape(x.shape)
    return out.astype(x.dtype)


def _block_forward(
    x: jax.Array,
    blk: dict[str, jax.Array],
    g_attn: jax.Array | None,
    g_mlp: jax.Array | None,
    cos: jax.Array,
    sin: jax.Array,
    causal_mask: jax.Array,
    cfg: ModelConfig,
    compute_dtype: jnp.dtype,
    res_mult: float = 1.0,
) -> jax.Array:
    b, t, d = x.shape
    rm_attn, rm_mlp = res_mult if isinstance(res_mult, tuple) else (res_mult, res_mult)
    h_heads = cfg.n_heads
    hd = cfg.head_dim
    dense = DENSE[0]

    def lin(a, w):  # a [b,t,k] -> [b,t,n]; MXFP8 block-scaled GEMM (fwd + both bwd GEMMs) on GPU
        return dense(a.reshape(b * t, a.shape[-1]), w).reshape(b, t, w.shape[1])

    # Attention sub-block
    h = rms_norm(x, g_attn, cfg.norm_eps).astype(compute_dtype)
    q = lin(h, blk["Wq"]).reshape(b, t, h_heads, hd)
    k = lin(h, blk["Wk"]).reshape(b, t, h_heads, hd)
    v = lin(h, blk["Wv"]).reshape(b, t, h_heads, hd)

    q = apply_rope(q.astype(jnp.float32), cos, sin).astype(compute_dtype)
    k = apply_rope(k.astype(jnp.float32), cos, sin).astype(compute_dtype)

    if ATTN[0] == "cudnn":  # flash attention, bf16 in, fp32 softmax inside the kernel (no MXFP8 attention path exists)
        attn_out = jax.nn.dot_product_attention(q, k, v.astype(compute_dtype), is_causal=True, implementation="cudnn").reshape(b, t, d)
    else:
        scores = jnp.einsum("bthd,bshd->bhts", q, k).astype(jnp.float32) / math.sqrt(hd)
        scores = jnp.where(causal_mask, scores, -1e9)
        probs = jax.nn.softmax(scores, axis=-1).astype(compute_dtype)
        attn_out = jnp.einsum("bhts,bshd->bthd", probs, v.astype(compute_dtype)).reshape(b, t, d)
    x = x + rm_attn * lin(attn_out, blk["Wo"]).astype(jnp.float32)

    # MLP sub-block
    h = rms_norm(x, g_mlp, cfg.norm_eps).astype(compute_dtype)
    mlp_hidden = jax.nn.gelu(lin(h, blk["W1"]).astype(jnp.float32)).astype(compute_dtype)
    x = x + rm_mlp * lin(mlp_hidden, blk["W2"]).astype(jnp.float32)
    return x



def _scaled_block(blk: dict[str, jax.Array], sc: dict[str, jax.Array]) -> dict[str, jax.Array]:
    return {
        k: sc[f"a_{k}"][:, None] * blk[k] * sc[f"b_{k}"][None, :]
        for k in ("Wq", "Wk", "Wv", "Wo", "W1", "W2")
    }


def _folded_block(
    blk: dict[str, jax.Array],
    norms: dict[str, jax.Array],
    variant: str,
    tf: dict[str, jax.Array],
) -> dict[str, jax.Array]:
    g_attn = norms["g_attn"][:, None]
    g_mlp = norms["g_mlp"][:, None]

    if variant == "permute":
        inv_p = tf["inv_perm"]
        return {
            "Wq": (g_attn * blk["Wq"])[inv_p, :],
            "Wk": (g_attn * blk["Wk"])[inv_p, :],
            "Wv": (g_attn * blk["Wv"])[inv_p, :],
            "Wo": blk["Wo"][:, inv_p],
            "W1": (g_mlp * blk["W1"])[inv_p, :],
            "W2": blk["W2"][:, inv_p],
        }
    if variant == "rotate_h":
        s = tf["signs"]
        return {
            "Wq": fwht(s[:, None] * (g_attn * blk["Wq"]), axis=0),
            "Wk": fwht(s[:, None] * (g_attn * blk["Wk"]), axis=0),
            "Wv": fwht(s[:, None] * (g_attn * blk["Wv"]), axis=0),
            "Wo": fwht(blk["Wo"] * s[None, :], axis=1),
            "W1": fwht(s[:, None] * (g_mlp * blk["W1"]), axis=0),
            "W2": fwht(blk["W2"] * s[None, :], axis=1),
        }
    if variant == "rotate_q":
        q = tf["Q"]
        return {
            "Wq": jnp.matmul(q, g_attn * blk["Wq"], precision=jax.lax.Precision.HIGHEST),
            "Wk": jnp.matmul(q, g_attn * blk["Wk"], precision=jax.lax.Precision.HIGHEST),
            "Wv": jnp.matmul(q, g_attn * blk["Wv"], precision=jax.lax.Precision.HIGHEST),
            "Wo": jnp.matmul(blk["Wo"], q.T, precision=jax.lax.Precision.HIGHEST),
            "W1": jnp.matmul(q, g_mlp * blk["W1"], precision=jax.lax.Precision.HIGHEST),
            "W2": jnp.matmul(blk["W2"], q.T, precision=jax.lax.Precision.HIGHEST),
        }
    if variant == "sign":
        s = tf["signs"]
        return {
            "Wq": s[:, None] * (g_attn * blk["Wq"]),
            "Wk": s[:, None] * (g_attn * blk["Wk"]),
            "Wv": s[:, None] * (g_attn * blk["Wv"]),
            "Wo": blk["Wo"] * s[None, :],
            "W1": s[:, None] * (g_mlp * blk["W1"]),
            "W2": blk["W2"] * s[None, :],
        }
    if variant in ("roth_attn", "roth_mlp"):
        # half-rotated blocks; the caller passes None for the folded half's gain and the pass-2 gain for the looped half
        r = _folded_block(blk, norms, "rotate_h", tf)
        if variant == "roth_attn":
            return {"Wq": r["Wq"], "Wk": r["Wk"], "Wv": r["Wv"], "Wo": r["Wo"], "W1": blk["W1"], "W2": blk["W2"]}
        return {"Wq": blk["Wq"], "Wk": blk["Wk"], "Wv": blk["Wv"], "Wo": blk["Wo"], "W1": r["W1"], "W2": r["W2"]}
    raise ValueError(f"Unsupported folded variant: {variant}")


def _rotate_in(x: jax.Array, variant: str, tf: dict[str, jax.Array]) -> jax.Array:
    if variant == "sign":
        return x * tf["signs"]
    if variant == "permute":
        return x[..., tf["perm"]]
    if variant == "rotate_h":
        return fwht(x, axis=-1) * tf["signs"]
    if variant == "rotate_q":
        return (x.astype(jnp.float32) @ tf["Q"]).astype(x.dtype)
    raise ValueError(variant)


def _rotate_out(delta: jax.Array, variant: str, tf: dict[str, jax.Array]) -> jax.Array:
    if variant == "sign":
        return delta * tf["signs"]
    if variant == "permute":
        return delta[..., tf["inv_perm"]]
    if variant == "rotate_h":
        return fwht(delta * tf["signs"], axis=-1)
    if variant == "rotate_q":
        return (delta.astype(jnp.float32) @ tf["Q"].T).astype(delta.dtype)
    raise ValueError(variant)


def forward_logits(
    params: dict[str, Any],
    tokens: jax.Array,
    variant: str,
    cfg: ModelConfig = ModelConfig(),
    fixed_transforms: dict[str, Any] | None = None,
    mode: str = "folded",
    compute_dtype: jnp.dtype = jnp.bfloat16,
    return_deltas: bool = False,
    return_hidden: bool = False,
    n_passes: int = 2,
) -> jax.Array | tuple[jax.Array, list[tuple[jax.Array, jax.Array]]]:
    """n_passes > 2 (evaluation only): the pass-2 computation of each block is applied n_passes-1 times in a row
    (same weights, same pass-2 gains, same fixed rotation). Deltas are reported for the first repeat only."""
    if mode not in ("folded", "activation"):
        raise ValueError(f"Unknown mode: {mode}")

    _, t = tokens.shape
    cos, sin = _rope_freqs(t, cfg.head_dim, cfg.rope_theta)
    causal_mask = jnp.tril(jnp.ones((t, t), dtype=jnp.bool_))[None, None, :, :] if ATTN[0] != "cudnn" else None

    embed = params["embed"]
    x = embed[tokens].astype(jnp.float32)
    deltas: list[tuple[jax.Array, jax.Array]] = []

    for i in range(cfg.n_blocks):
        blk = params["blocks"][i]
        n1 = params["norms_pass1"][i]
        x_before = x
        rm = (params["gates"][i]["attn"], params["gates"][i]["mlp"]) if variant == "base_gate1" else RES_MULT.get(variant, 1.0)
        x = _block_forward(x, blk, n1["g_attn"], n1["g_mlp"], cos, sin, causal_mask, cfg, compute_dtype, rm)
        delta1 = x - x_before

        if variant in BASES:
            if return_deltas:
                deltas.append((delta1, jnp.zeros_like(delta1)))
            continue

        n2 = params["norms_pass2"][i]
        x_mid = x
        v2 = GATED.get(variant, variant)
        rm2 = (params["gates"][i]["attn"], params["gates"][i]["mlp"]) if variant in GATED else None

        def second(x, blk=blk, n2=n2, i=i, v2=v2, rm2=rm2):
            variant = v2

            if variant == "untied":
                x = _block_forward(
                    x, params["blocks_pass2"][i], n2["g_attn"], n2["g_mlp"], cos, sin, causal_mask, cfg, compute_dtype
                )
            elif variant in ("loop", "loop_mup"):
                x = _block_forward(x, blk, n2["g_attn"], n2["g_mlp"], cos, sin, causal_mask, cfg, compute_dtype,
                                   rm2 if rm2 is not None else rm)
            elif variant in ("scale", "scale_fast"):
                x = _block_forward(
                    x, _scaled_block(blk, params["scales"][i]), n2["g_attn"], n2["g_mlp"], cos, sin, causal_mask, cfg, compute_dtype
                )
            elif variant in ("roth_attn", "roth_mlp"):
                if mode != "folded":
                    raise ValueError(f"{variant}: folded mode only (tests.py checks it against an explicit reference)")
                tf = fixed_transforms["blocks"][i]
                eff_blk = _folded_block(blk, n2, variant, tf)
                ga = None if variant == "roth_attn" else n2["g_attn"]
                gm = n2["g_mlp"] if variant == "roth_attn" else None
                x = _block_forward(x, eff_blk, ga, gm, cos, sin, causal_mask, cfg, compute_dtype)
            elif variant in ("permute", "rotate_h", "rotate_q", "sign"):
                if fixed_transforms is None:
                    raise ValueError(f"{variant} requires fixed_transforms")
                tf = fixed_transforms["blocks"][i]
                if mode == "activation":
                    if rm2 is not None:
                        raise ValueError("gated variants: folded mode only")
                    xr = _rotate_in(x, variant, tf)
                    xr_out = _block_forward(
                        xr, blk, n2["g_attn"], n2["g_mlp"], cos, sin, causal_mask, cfg, compute_dtype
                    )
                    x = x + _rotate_out(xr_out - xr, variant, tf)
                else:
                    eff_blk = _folded_block(blk, n2, variant, tf)
                    x = _block_forward(x, eff_blk, None, None, cos, sin, causal_mask, cfg, compute_dtype,
                                       rm2 if rm2 is not None else 1.0)
            else:
                raise ValueError(f"Unknown variant: {variant}")
            return x

        x = second(x)
        x_after2 = x
        for _ in range(n_passes - 2):
            x = second(x)

        if return_deltas:
            deltas.append((delta1, x_after2 - x_mid))

    h_final = rms_norm(x, params["g_final"], cfg.norm_eps).astype(compute_dtype)
    if return_hidden:
        return (h_final, deltas) if return_deltas else h_final
    bb, tt, dd = h_final.shape
    logits = DENSE[0](h_final.reshape(bb * tt, dd), embed.T).reshape(bb, tt, -1).astype(jnp.float32)

    if return_deltas:
        return logits, deltas
    return logits


def count_params(variant: str, cfg: ModelConfig = ModelConfig()) -> dict[str, int]:
    params = init_params(0, variant, cfg)
    fixed = init_fixed_transforms(variant, cfg)
    trainable = int(sum(x.size for x in jax.tree_util.tree_leaves(params)))
    block_trainable = int(
        sum(x.size for x in jax.tree_util.tree_leaves(params["blocks"]))
        + sum(x.size for x in jax.tree_util.tree_leaves(params.get("blocks_pass2", [])))
        + sum(x.size for x in jax.tree_util.tree_leaves(params.get("scales", [])))
        + sum(x.size for x in jax.tree_util.tree_leaves(params.get("gates", [])))
    )
    fixed_elems = int(sum(x.size for x in jax.tree_util.tree_leaves(fixed))) if fixed is not None else 0
    return {
        "stored_params": trainable + fixed_elems,
        "trainable_params": trainable,
        "trainable_block_params": block_trainable,
        "non_embed_trainable_params": trainable - params["embed"].size,
        "fixed_buffer_elems": fixed_elems,
    }


def analytical_fwd_flops_per_token(
    variant: str,
    cfg: ModelConfig = ModelConfig(),
    mode: str = "folded",
) -> int:
    """
    Analytical forward FLOPs/token (1 MAC = 2 FLOPs):
    - Per block pass: 4*2*d^2 (Q,K,V,O) + 2*2*d*4d (MLP W1,W2) + 4*T*d (full T*T attn scores & value mix)
      = 24*d^2 + 4*T*d.
    - LM head: 2*d*vocab_size.
    - Activation mode extras per 2nd pass:
      * rotate_q: 2 dense dxd matmuls -> 4*d^2
      * rotate_h: 2 FWHTs of length d (d*log2(d) add/sub + d sign/scale) -> 2*d*(log2(d) + 1)
      * permute: indexing only -> 0
    - Folded mode: 0 extra per-token FLOPs (folding is O(1) per optimizer step, amortized over 262,144 tokens).
    """
    d = cfg.d_model
    t = cfg.seq_len
    per_pass = 24 * d * d + 4 * t * d
    n_passes = num_virtual_layers(variant, cfg)
    lm_head = 2 * d * cfg.vocab_size
    extra = 0
    if mode == "activation" and variant != "base":
        if variant == "rotate_q":
            extra = cfg.n_blocks * (4 * d * d)
        elif variant == "rotate_h":
            extra = cfg.n_blocks * (2 * d * (d.bit_length() - 1 + 1))
    return n_passes * per_pass + lm_head + extra
