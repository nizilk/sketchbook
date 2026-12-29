import os
os.environ["CUDA_VISIBLE_DEVICES"]="3"

import numpy as np
import torch
import gc
import joblib


def evaluate_reconstruction(
    model,
    test_sequences,
    method,
    train_mean,
    train_std,
    device="cuda",
):
    """
    Evaluate one trained LFADS or PCA model.

    test_sequences:
        List of arrays. Each array has shape [T, D].

    PCA requirement:
        PCA must be fitted on training data that was
        standardized with train_mean and train_std.

    LFADS requirement:
        model must be trained with the same normalizer.
    """

    train_mean = np.asarray(train_mean, dtype=np.float64)
    train_std = np.asarray(train_std, dtype=np.float64)

    if np.any(train_std <= 0):
        raise ValueError("train_std must be positive.")

    if len(test_sequences) == 0:
        raise ValueError("test_sequences is empty.")

    feature_dim = len(train_mean)

    if len(train_std) != feature_dim:
        raise ValueError("train_mean and train_std have different sizes.")

    # Accumulate metrics without storing all reconstructions.
    total_squared_error = 0.0
    total_squared_target = 0.0
    sum_target = np.zeros(feature_dim, dtype=np.float64)
    sum_target_squared = np.zeros(feature_dim, dtype=np.float64)

    total_tokens = 0

    if method == "lfads":
        model = model.to(device)
        model.eval()

        model_mean = model.input_mean.detach().cpu().numpy()
        model_std = model.input_std.detach().cpu().numpy()

        if not np.allclose(model_mean, train_mean, rtol=1e-5, atol=1e-7):
            raise ValueError("LFADS input_mean does not match train_mean.")

        if not np.allclose(model_std, train_std, rtol=1e-5, atol=1e-7):
            raise ValueError("LFADS input_std does not match train_std.")

    try:
        for sequence in test_sequences:

            x = np.asarray(sequence, dtype=np.float32)

            if x.ndim != 2 or x.shape[1] != feature_dim:
                raise ValueError(
                    f"Expected sequence shape [T, {feature_dim}], "
                    f"got {x.shape}"
                )

            if len(x) == 0:
                raise ValueError("A test sequence is empty.")

            if not np.isfinite(x).all():
                raise ValueError("Test sequence contains NaN or Inf.")

            # Standardize using training-set statistics only.
            x_norm = (x - train_mean) / train_std

            if method == "lfads":
                with torch.no_grad():
                    x_tensor = torch.as_tensor(
                        x,
                        dtype=torch.float32,
                        device=device,
                    ).unsqueeze(0)

                    # [1, T, D] -> [1, T, latent_dim]
                    factors = model.encode(x_tensor)

                    # Decoder output is in normalized coordinates.
                    reconstruction = model.observation_readout(
                        factors
                    ).squeeze(0).cpu().numpy()

                del x_tensor, factors

            elif method == "pca":
                # PCA was fitted on standardized training data.
                latent = model.transform(x_norm)
                reconstruction = model.inverse_transform(latent)

            elif method == "mean":
                reconstruction = np.zeros_like(x_norm)

            else:
                raise ValueError(
                    "method must be 'lfads' or 'pca'."
                )

            if reconstruction.shape != x_norm.shape:
                raise ValueError(
                    f"Reconstruction shape mismatch: "
                    f"{reconstruction.shape} vs {x_norm.shape}"
                )

            if not np.isfinite(reconstruction).all():
                raise ValueError("Reconstruction contains NaN or Inf.")

            error = reconstruction - x_norm

            total_squared_error += np.sum(error ** 2)
            total_squared_target += np.sum(x_norm ** 2)

            sum_target += np.sum(x_norm, axis=0)
            sum_target_squared += np.sum(x_norm ** 2, axis=0)

            total_tokens += len(x_norm)

    finally:
        if method == "lfads":
            model.cpu()

    n_values = total_tokens * feature_dim

    mse = total_squared_error / n_values
    rmse = np.sqrt(mse)

    relative_error = (
        total_squared_error
        / max(total_squared_target, 1e-12)
    )

    # Standard R²: compare against the test-set feature means.
    total_variance = np.sum(
        sum_target_squared
        - sum_target ** 2 / total_tokens
    )

    r2 = (
        1.0 - total_squared_error / total_variance
        if total_variance > 1e-12
        else float("nan")
    )

    return {
        "method": method,
        "MSE": float(mse),
        "RMSE": float(rmse),
        "Relative_Error": float(relative_error),
        "R2": float(r2),
        "num_sequences": len(test_sequences),
        "num_tokens": total_tokens,
    }




def evaluate_layerwise_lfads(
    models,
    layer_sequences,
    device="cuda",
):
    """
    models:
        29 trained LFADS models.

    layer_sequences:
        29 lists.
        Each sequence has shape [T, 1024].
    """

    if len(models) != len(layer_sequences):
        raise ValueError("Layer count mismatch.")

    results = []

    for layer, (model, sequences) in enumerate(
        zip(models, layer_sequences)
    ):
        train_mean = (
            model.input_mean.detach().cpu().numpy()
        )
        train_std = (
            model.input_std.detach().cpu().numpy()
        )

        result = evaluate_reconstruction(
            model=model,
            test_sequences=sequences,
            method="lfads",
            train_mean=train_mean,
            train_std=train_std,
            device=device,
        )

        result["layer"] = layer
        results.append(result)

        print(
            f"Layer {layer}: "
            f"MSE={result['MSE']:.6f}, "
            f"RMSE={result['RMSE']:.6f}, "
            f"R2={result['R2']:.6f}"
        )

    return results


def evaluate_layerwise_baselines(
    pca_models,
    layer_sequences,
):
    results = []

    for layer, (pca_info, sequences) in enumerate(
        zip(pca_models, layer_sequences)
    ):
        train_mean = pca_info["mean"]
        train_std = pca_info["std"]
        pca = pca_info["pca"]

        for method, reducer in [
            ("pca", pca),
            ("mean", None),
        ]:
            result = evaluate_reconstruction(
                model=reducer,
                test_sequences=sequences,
                method=method,
                train_mean=train_mean,
                train_std=train_std,
                device="cpu",
            )

            result["layer"] = layer
            results.append(result)

            print(
                f"{method.upper()} Layer {layer}: "
                f"MSE={result['MSE']:.6f}, "
                f"RMSE={result['RMSE']:.6f}, "
                f"R2={result['R2']:.6f}"
            )

    return results


from extract import (
    load_data,
    load_model,
    generate_batch,
    extract_hidden_states,
)
from test import (
    CONFIG,
    collect_trajectories,
    extract_fit_hidden_states,
    collect_layer_sequences
)

test_data = load_data(CONFIG["gsm8k_dir"])["test"]
model, tokenizer = load_model(CONFIG["model_path"])
model.eval()

from reducers import load_layerwise_lfads

models, metadata = load_layerwise_lfads(
    "./dynamics_results/lfads_models.pt",
    device="cpu",
)

training_ids = set(
    metadata["training_question_ids"]
)


records = collect_trajectories(
    test_data,
    model,
    tokenizer,
    size = CONFIG["eval_num_questions"],
    exclude_question_ids = training_ids
)

hidden_records = extract_fit_hidden_states(
    records,
    model,
)


del model
del tokenizer
gc.collect()
torch.cuda.empty_cache()

# 1. Organize Hidden States by layer.
eval_layer_sequences = collect_layer_sequences(
    hidden_records
)

# 2. Evaluate all LFADS layers.
lfads_results = evaluate_layerwise_lfads(
    models,
    eval_layer_sequences,
    device="cuda",
)

# 3. Load PCA models.
pca_models = joblib.load(
    "./dynamics_results/pca_models.pkl"
)

# 4. Evaluate PCA and Mean.
baseline_results = evaluate_layerwise_baselines(
    pca_models,
    eval_layer_sequences,
)

results = lfads_results + baseline_results

# 5. Save evaluation results.
import json

result_path = os.path.join(
    "./dynamics_results",
    "lfads_eval_results.json",
)

with open(result_path, "w", encoding="utf-8") as f:
    json.dump(
        results,
        f,
        indent=2,
        ensure_ascii=False,
    )

print("Evaluation saved:", result_path)

# 6. Release memory.
del eval_layer_sequences
del hidden_records
del models

gc.collect()
torch.cuda.empty_cache()
