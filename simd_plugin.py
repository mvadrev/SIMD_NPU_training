"""
simd_plugin.py  —  Pluggable SIMD MatMul for TensorFlow
========================================================

Supports:
  - float32 (AVX2: 8 floats/reg) and float64 (AVX2: 4 doubles/reg)
  - 2D matrices and batched 3D/4D tensors
  - Eager mode AND graph mode (tf.function / model.predict())
  - Correct 1st-order gradients for backprop
  - SIMDDense: drop-in Keras Dense replacement
  - convert_to_simd(model): swaps all Dense layers in any Keras model
"""

import os
import ctypes
import numpy as np
import tensorflow as tf

# ── Load DLL ──────────────────────────────────────────────
_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "simd_matmul.dll")
_lib = ctypes.CDLL(_LIB_PATH)

def _setup(name, ctype):
    fn = getattr(_lib, name)
    fn.restype  = None
    fn.argtypes = [ctypes.POINTER(ctype), ctypes.POINTER(ctype),
                   ctypes.POINTER(ctype), ctypes.c_int]
    return fn

_f64     = _setup("simd_matmul",            ctypes.c_double)
_f64_thr = _setup("simd_matmul_threaded",   ctypes.c_double)
_f32     = _setup("simd_matmul_f32",        ctypes.c_float)
_f32_thr = _setup("simd_matmul_threaded_f32", ctypes.c_float)

# ── Core numpy-level 2D multiply ──────────────────────────
def _matmul_2d(A: np.ndarray, B: np.ndarray, threaded=False) -> np.ndarray:
    """
    Call the SIMD DLL for a 2D multiply.  Pads to square internally.
    Accepts float32 or float64; routes to the correct DLL function.
    """
    assert A.ndim == B.ndim == 2
    M, K  = A.shape
    K2, N = B.shape
    assert K == K2

    dtype = A.dtype  # preserve original dtype
    if dtype == np.float32:
        ctype, f, ft = ctypes.c_float,  _f32, _f32_thr
    else:
        A, B  = A.astype(np.float64), B.astype(np.float64)
        dtype = np.float64
        ctype, f, ft = ctypes.c_double, _f64, _f64_thr

    n  = max(M, K, N)
    Ap = np.zeros((n, n), dtype=dtype); Ap[:M, :K] = A
    Bp = np.zeros((n, n), dtype=dtype); Bp[:K, :N] = B
    Cp = np.zeros((n, n), dtype=dtype)

    ptr = lambda x: x.ctypes.data_as(ctypes.POINTER(ctype))
    (ft if threaded else f)(ptr(Ap), ptr(Bp), ptr(Cp), ctypes.c_int(n))
    return Cp[:M, :N].copy()


def _np_matmul(A: np.ndarray, B: np.ndarray, threaded=False) -> np.ndarray:
    """
    Batched SIMD matmul.  Handles 2D, 3D [batch,M,K]@[batch,K,N],
    and 4D [b0,b1,M,K]@[b0,b1,K,N] by looping over batch dims.
    """
    if A.ndim == 2:
        return _matmul_2d(A, B, threaded)
    if A.ndim == 3:
        return np.stack([_matmul_2d(A[i], B[i], threaded) for i in range(A.shape[0])])
    if A.ndim == 4:
        return np.stack([[_matmul_2d(A[i,j], B[i,j], threaded)
                          for j in range(A.shape[1])]
                         for i in range(A.shape[0])])
    raise ValueError(f"Unsupported ndim: {A.ndim}")


# ── TF op: graph-mode compatible via tf.py_function ───────
def _simd_matmul_forward(A: tf.Tensor, B: tf.Tensor) -> tf.Tensor:
    dtype = A.dtype
    def _fn(a, b):
        result = _np_matmul(a.numpy(), b.numpy())
        return result.astype(a.numpy().dtype)
    result = tf.py_function(_fn, [A, B], dtype)
    # Restore shape info that py_function drops (needed for Keras layer building)
    if A.shape.rank is not None:
        out_shape = A.shape[:-1].concatenate(B.shape[-1:])
        result.set_shape(out_shape)
    return result


def simd_matmul_op(A: tf.Tensor, B: tf.Tensor) -> tf.Tensor:
    """
    Forward + backward SIMD matmul op.
    Works in eager mode AND inside tf.function / model.predict().
    Gradient: dA = upstream @ B^T,  dB = A^T @ upstream
    """
    @tf.custom_gradient
    def _op(A, B):
        C = _simd_matmul_forward(A, B)
        C = tf.ensure_shape(C, [*A.shape[:-1], B.shape[-1]] if A.shape.rank else None)

        def grad_fn(upstream):
            def _dA(up, b): return _np_matmul(
                up.numpy(), np.swapaxes(b.numpy(), -1, -2)).astype(up.numpy().dtype)
            def _dB(a, up): return _np_matmul(
                np.swapaxes(a.numpy(), -1, -2), up.numpy()).astype(up.numpy().dtype)
            dA = tf.py_function(_dA, [upstream, B], A.dtype)
            dB = tf.py_function(_dB, [A, upstream], B.dtype)
            return dA, dB

        return C, grad_fn
    return _op(A, B)


def matmul(A, B):
    """Public entry point. Accepts TF tensors or numpy arrays."""
    A = tf.cast(tf.convert_to_tensor(A), tf.float32)
    B = tf.cast(tf.convert_to_tensor(B), tf.float32)
    return simd_matmul_op(A, B)


# ── Keras layer ────────────────────────────────────────────
class SIMDDense(tf.keras.layers.Layer):
    """
    Drop-in replacement for tf.keras.layers.Dense.
    Uses the SIMD AVX2+FMA kernel for the weight multiply.
    """
    def __init__(self, units, activation=None, use_bias=True, **kwargs):
        super().__init__(**kwargs)
        self.units      = units
        self.activation = tf.keras.activations.get(activation)
        self.use_bias   = use_bias

    def build(self, input_shape):
        self.kernel = self.add_weight(
            name="kernel", shape=[input_shape[-1], self.units],
            initializer="glorot_uniform", trainable=True)
        if self.use_bias:
            self.bias = self.add_weight(
                name="bias", shape=[self.units],
                initializer="zeros", trainable=True)
        super().build(input_shape)

    def call(self, inputs):
        # Flatten batch dims to 2D, matmul, reshape back
        orig_shape = tf.shape(inputs)
        rank = inputs.shape.rank
        if rank > 2:
            flat = tf.reshape(inputs, [-1, inputs.shape[-1]])
        else:
            flat = inputs

        out = simd_matmul_op(tf.cast(flat, tf.float32),
                             tf.cast(self.kernel, tf.float32))
        out = tf.cast(out, inputs.dtype)

        if rank > 2:
            new_shape = tf.concat([orig_shape[:-1], [self.units]], axis=0)
            out = tf.reshape(out, new_shape)

        if self.use_bias:
            out = out + self.bias
        return self.activation(out) if self.activation else out

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"units": self.units,
                    "activation": tf.keras.activations.serialize(self.activation),
                    "use_bias": self.use_bias})
        return cfg


# ── Model converter ────────────────────────────────────────
def convert_to_simd(model: tf.keras.Model) -> tf.keras.Model:
    """
    Return a new Sequential model where every Dense layer is replaced with
    SIMDDense, preserving trained weights.  Non-Dense layers are kept as-is.
    """
    new_model = tf.keras.Sequential(name=model.name + "_simd")

    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Dense):
            cfg = layer.get_config()
            new_model.add(SIMDDense(
                units      = cfg["units"],
                activation = cfg["activation"],
                use_bias   = cfg["use_bias"],
                name       = layer.name + "_simd",
            ))
        else:
            new_model.add(layer)

    # Force a build so all weights are allocated
    dummy = tf.zeros([1, *model.input_shape[1:]])
    new_model(dummy)

    # Copy weights: original Dense → new SIMDDense
    orig_dense = [l for l in model.layers     if isinstance(l, tf.keras.layers.Dense)]
    simd_dense = [l for l in new_model.layers if isinstance(l, SIMDDense)]
    for src, dst in zip(orig_dense, simd_dense):
        dst.set_weights(src.get_weights())

    return new_model


# ── Self-test ──────────────────────────────────────────────
if __name__ == "__main__":
    import os; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

    # 2D float32
    A = np.random.randn(5, 4).astype(np.float32)
    B = np.random.randn(4, 6).astype(np.float32)
    err = np.max(np.abs(matmul(A, B).numpy() - A @ B))
    print(f"2D  float32  max_err={err:.2e}  {'PASS' if err < 1e-4 else 'FAIL'}")

    # 3D batched
    A3 = np.random.randn(3, 5, 4).astype(np.float32)
    B3 = np.random.randn(3, 4, 6).astype(np.float32)
    ref3 = np.einsum("bij,bjk->bik", A3, B3)
    err3 = np.max(np.abs(matmul(A3, B3).numpy() - ref3))
    print(f"3D  batched  max_err={err3:.2e}  {'PASS' if err3 < 1e-4 else 'FAIL'}")

    # Inside tf.function (graph mode)
    @tf.function
    def graph_fn(a, b): return matmul(a, b)
    err_g = np.max(np.abs(graph_fn(A, B).numpy() - A @ B))
    print(f"graph-mode   max_err={err_g:.2e}  {'PASS' if err_g < 1e-4 else 'FAIL'}")

    print("simd_plugin OK")
