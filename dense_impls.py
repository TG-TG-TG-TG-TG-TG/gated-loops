"""Pluggable linear-layer implementations for model.py: dense(x2d [M,K] bf16, w [K,N] f32 master) -> [M,N] bf16.

bf16        : BF16 x BF16, FP32 accumulate (cuBLAS), bf16 out
fp8cs_jax   : native-JAX FP8 current scaling: fprop e4m3 x e4m3, dgrad e5m2 x e4m3, wgrad e4m3 x e5m2,
              per-tensor amax scales computed every step (custom_vjp; XLA lowers f8 dots to cuBLASLt)
mxfp8_jax   : jax.nn.scaled_dot_general with the 'mxfp8' config (fwd + both bwd GEMMs block-scaled)
nvfp4_jax   : jax.nn.scaled_dot_general with the 'nvfp4' config (global scale from the per-tensor amax)
te_*        : Transformer Engine JAX (te_dense.py), only in ~/.venv-te
"""
import jax, jax.numpy as jnp
from jax import lax

F32, BF16 = jnp.float32, jnp.bfloat16
E4M3, E5M2 = jnp.float8_e4m3fn, jnp.float8_e5m2
NN = (((1,), (0,)), ((), ()))


def bf16(x, w):
    return jnp.dot(x.astype(BF16), w.astype(BF16), preferred_element_type=BF16)


def _q(x, dt, maxv):
    amax = jnp.max(jnp.abs(x)).astype(F32)
    s = maxv / jnp.maximum(amax, 1e-12)
    return (x.astype(F32) * s).astype(dt), s


@jax.custom_vjp
def fp8cs_jax(x, w):
    return _fp8_fwd(x, w)[0]


def _fp8_fwd(x, w):
    xq, sx = _q(x, E4M3, 448.0)
    wq, sw = _q(w, E4M3, 448.0)
    y = lax.dot_general(xq, wq, NN, preferred_element_type=BF16) * (1.0 / (sx * sw)).astype(BF16)
    return y, (xq, sx, wq, sw)


def _fp8_bwd(res, g):
    xq, sx, wq, sw = res
    gq, sg = _q(g, E5M2, 57344.0)
    dx = lax.dot_general(gq, wq, (((1,), (1,)), ((), ())), preferred_element_type=BF16) * (1.0 / (sg * sw)).astype(BF16)
    dw = lax.dot_general(xq, gq, (((0,), (0,)), ((), ())), preferred_element_type=F32) * (1.0 / (sx * sg))
    return dx, dw


fp8cs_jax.defvjp(_fp8_fwd, _fp8_bwd)


def mxfp8_jax(x, w):
    cfg = [jax.nn.get_scaled_dot_general_config("mxfp8")] * 3
    return jax.nn.scaled_dot_general(x.astype(BF16), w.astype(BF16), NN, preferred_element_type=BF16, configs=cfg)


# Built once at import with a concrete numpy global_scale: get_scaled_dot_general_config("nvfp4") calls jnp.ones,
# which is a tracer when called inside the traced step and leaks through scaled_dot_general's custom_vjp.
import numpy as _np
_NVFP4_CFG = [jax.nn.get_scaled_dot_general_config("nvfp4", global_scale=_np.ones((1,), _np.float32))] * 3


def nvfp4_jax(x, w):
    # Per-tensor global scale applied OUTSIDE the config: JAX's own path does exactly `x /= global_scale` before
    # quantising and `out *= gs_a * gs_b` after (jax/_src/cudnn/scaled_matmul_stablehlo.py:549/594), but a traced
    # global_scale inside the config leaks a tracer under lax.scan + jax.checkpoint (UnexpectedTracerError).
    gx = lax.stop_gradient(jnp.max(jnp.abs(x)).astype(F32) / (448.0 * 6.0))
    gw = lax.stop_gradient(jnp.max(jnp.abs(w)).astype(F32) / (448.0 * 6.0))
    cfg = _NVFP4_CFG
    xs = (x.astype(F32) / gx).astype(BF16)
    ws = (w.astype(F32) / gw).astype(BF16)
    y = jax.nn.scaled_dot_general(xs, ws, NN, preferred_element_type=F32, configs=cfg)
    return (y * (gx * gw)).astype(BF16)


IMPLS = dict(bf16=bf16, fp8cs_jax=fp8cs_jax, mxfp8_jax=mxfp8_jax, nvfp4_jax=nvfp4_jax)


def get(name):
    if name.startswith("te_"):
        import te_dense
        return te_dense.get(name)
    return IMPLS[name]
