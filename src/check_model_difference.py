
import os
import hashlib
import numpy as np
import tensorflow as tf

MODEL_1 = "models/best_model.keras"
MODEL_2 = "models/mobilenet_v2_tempered_final.keras"


def get_weight_hash(model):
    h = hashlib.sha256()

    for weight in model.get_weights():
        h.update(np.asarray(weight).tobytes())

    return h.hexdigest()


def compare_models(path1, path2):
    print("\nLoading Experiment 1...")
    model1 = tf.keras.models.load_model(
        path1, compile=False
    )

    print("Loading Experiment 2...")
    model2 = tf.keras.models.load_model(
        path2, compile=False
    )

    print("\nMODEL INFORMATION")
    print("Model 1:", path1)
    print("Model 2:", path2)
    print("Model 1 input:", model1.input_shape)
    print("Model 2 input:", model2.input_shape)
    print("Model 1 output:", model1.output_shape)
    print("Model 2 output:", model2.output_shape)

    weights1 = model1.get_weights()
    weights2 = model2.get_weights()

    print("\nWEIGHT COMPARISON")
    print("Number of weight arrays:", len(weights1), len(weights2))

    if len(weights1) != len(weights2):
        print("Different weight structures.")
        return

    different_arrays = 0
    max_difference = 0.0

    for w1, w2 in zip(weights1, weights2):
        if w1.shape != w2.shape:
            print("Weight shape mismatch:", w1.shape, w2.shape)
            return

        difference = np.max(np.abs(w1 - w2))
        max_difference = max(max_difference, float(difference))

        if not np.array_equal(w1, w2):
            different_arrays += 1

    print("Different weight arrays:", different_arrays)
    print("Maximum weight difference:", max_difference)

    print("\nWEIGHT FINGERPRINTS")
    print("Model 1:", get_weight_hash(model1))
    print("Model 2:", get_weight_hash(model2))

    if different_arrays == 0:
        print("\nWARNING: BOTH MODELS HAVE IDENTICAL WEIGHTS!")
    else:
        print("\nSUCCESS: MODEL WEIGHTS ARE DIFFERENT!")


if __name__ == "__main__":
    for path in [MODEL_1, MODEL_2]:
        if not os.path.exists(path):
            raise FileNotFoundError(path)

    compare_models(MODEL_1, MODEL_2)
