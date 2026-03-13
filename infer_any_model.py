"""
infer_any_model.py  —  SIMD inference on any Keras model
=========================================================

Demonstrates convert_to_simd() on a 3-layer MLP:
  1. Build + train a standard Keras model
  2. Convert all Dense layers to SIMDDense
  3. Run model.predict() on both and compare outputs + latency
"""

import os, sys, time
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"
sys.path.insert(0, "C:\\tf")

import numpy as np
import tensorflow as tf
from simd_plugin import SIMDDense, convert_to_simd

# ── Reproducibility ────────────────────────────────────────
np.random.seed(0); tf.random.set_seed(0)

# ── Synthetic dataset (classification, 8 features, 3 classes) ──
N, F, CLASSES = 1000, 8, 3
X = np.random.randn(N, F).astype(np.float32)
y = (X[:, 0] + X[:, 1] > 0).astype(np.int32) + (X[:, 2] > 0.5).astype(np.int32)
Y = tf.keras.utils.to_categorical(y, CLASSES).astype(np.float32)

X_train, X_test = X[:800], X[800:]
Y_train, Y_test = Y[:800], Y[800:]

# ── Build standard Keras MLP ───────────────────────────────
def build_model():
    return tf.keras.Sequential([
        tf.keras.layers.Dense(32,      activation="relu", input_shape=(F,)),
        tf.keras.layers.Dense(16,      activation="relu"),
        tf.keras.layers.Dense(CLASSES, activation="softmax"),
    ], name="mlp")

model = build_model()
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.fit(X_train, Y_train, epochs=30, batch_size=64, verbose=0)

# ── Convert to SIMD ────────────────────────────────────────
simd_model = convert_to_simd(model)

# ── Compare outputs ────────────────────────────────────────
print("\n" + "="*56)
print("  SIMD Inference POC — 3-layer MLP")
print(f"  Architecture: Dense(32,relu) -> Dense(16,relu) -> Dense({CLASSES},softmax)")
print(f"  Test samples: {len(X_test)}")
print("="*56)

# Warm-up
_ = model.predict(X_test, verbose=0)
_ = simd_model.predict(X_test, verbose=0)

RUNS = 5
t0 = time.perf_counter()
for _ in range(RUNS): ref_out  = model.predict(X_test, verbose=0)
t_orig = (time.perf_counter() - t0) / RUNS * 1000

t0 = time.perf_counter()
for _ in range(RUNS): simd_out = simd_model.predict(X_test, verbose=0)
t_simd = (time.perf_counter() - t0) / RUNS * 1000

max_err = np.max(np.abs(ref_out - simd_out))
acc_orig = np.mean(np.argmax(ref_out,  1) == np.argmax(Y_test, 1))
acc_simd = np.mean(np.argmax(simd_out, 1) == np.argmax(Y_test, 1))

print(f"\n  Correctness (max abs diff) : {max_err:.2e}  "
      f"{'PASS' if max_err < 1e-4 else 'FAIL'}")
print(f"  Original accuracy          : {acc_orig*100:.1f}%")
print(f"  SIMD     accuracy          : {acc_simd*100:.1f}%")
print(f"\n  Latency (avg over {RUNS} runs):")
print(f"    Original Keras model     : {t_orig:.3f} ms")
print(f"    SIMD-converted model     : {t_simd:.3f} ms")

print("\n  Layer mapping:")
for orig, simd in zip(model.layers, simd_model.layers):
    tag = " <- SIMDDense" if isinstance(simd, SIMDDense) else ""
    print(f"    {orig.name:20s}  ->  {simd.name}{tag}")

print("="*56 + "\n")
