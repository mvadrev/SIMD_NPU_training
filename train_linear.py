"""
train_linear.py  —  Linear Regression trained with SIMD MatMul
===============================================================

Model:  y_pred = X @ W + b       (W: [features, 1], b: scalar)
Loss:   MSE = mean((y_pred - y)^2)
Opt:    vanilla gradient descent

All matrix multiplications are dispatched to simd_matmul.dll
(AVX2 + FMA compiled core) via simd_plugin.py instead of
TensorFlow's built-in MatMul kernel — same as what a
PluggableDevice would do, but wired up through the Python
custom-gradient mechanism.
"""

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"   # silence oneDNN noise
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"

import sys
sys.path.insert(0, "C:\\tf")   # our --target install location

import numpy as np
import tensorflow as tf
from simd_plugin import matmul as simd_matmul

# ── Reproducibility ────────────────────────────────────────
np.random.seed(42)
tf.random.set_seed(42)

# ── Synthetic dataset ──────────────────────────────────────
# True model:  y = X @ W_true + 2.0 + noise
N_SAMPLES  = 200
N_FEATURES = 4

W_true = np.array([[1.5], [-2.0], [0.8], [3.2]], dtype=np.float32)
b_true = 2.0

X_np = np.random.randn(N_SAMPLES, N_FEATURES)
y_np = X_np @ W_true + b_true + 0.1 * np.random.randn(N_SAMPLES, 1)

X = tf.constant(X_np, dtype=tf.float32)
y = tf.constant(y_np, dtype=tf.float32)

# ── Model parameters ───────────────────────────────────────
W = tf.Variable(np.zeros((N_FEATURES, 1)),  dtype=tf.float32, name="W")
b = tf.Variable([[0.0]],                     dtype=tf.float32, name="b")

LR     = 0.05
EPOCHS = 200

# ── Training loop ──────────────────────────────────────────
print("\n" + "="*56)
print("  Linear Regression  —  SIMD MatMul backend")
print(f"  Dataset : {N_SAMPLES} samples, {N_FEATURES} features")
print(f"  LR={LR}, epochs={EPOCHS}")
print("="*56)
print(f"  {'Epoch':>6}  {'MSE Loss':>12}  {'W[0]':>8}  {'W[1]':>8}")
print(f"  {'-'*6}  {'-'*12}  {'-'*8}  {'-'*8}")

for epoch in range(1, EPOCHS + 1):
    with tf.GradientTape() as tape:
        # ← SIMD core handles this multiply
        y_pred = simd_matmul(X, W) + b
        loss   = tf.reduce_mean(tf.square(y_pred - y))

    grads    = tape.gradient(loss, [W, b])
    W.assign_sub(LR * grads[0])
    b.assign_sub(LR * grads[1])

    if epoch % 20 == 0 or epoch == 1:
        print(f"  {epoch:>6}  {loss.numpy():>12.6f}"
              f"  {W.numpy()[0,0]:>8.4f}  {W.numpy()[1,0]:>8.4f}")

# ── Final results ──────────────────────────────────────────
print("="*56)
print("\n  Learned parameters:")
for i, (w_l, w_t) in enumerate(zip(W.numpy().flatten(), W_true.flatten())):
    print(f"    W[{i}]  learned={w_l:+.4f}   true={w_t:+.4f}")
print(f"    b     learned={b.numpy()[0,0]:+.4f}   true={b_true:+.4f}")

final_loss = tf.reduce_mean(tf.square(simd_matmul(X, W) + b - y)).numpy()
print(f"\n  Final MSE : {final_loss:.6f}")
print("="*56 + "\n")
