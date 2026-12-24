
import os


import torch
import numpy as np
from tqdm import tqdm

from extract import (
    load_data,
    load_model,
    generate_batch,
    extract_hidden_states,
)


# ============================================================
# 1. 实验配置
# ============================================================

CONFIG = {
    "model_path": "/data0/wangleyan/workplace/models/Qwen3-0.6B",
    "gsm8k_dir": "/data0/wangleyan/workplace/data/gsm8k/main",
    "output_dir": "./dynamics_results",

    # 轨迹采集
    "num_questions": 10,   # 使用 200 道题目
    "num_rollouts": 4,     # 每道题生成 10 条回答
    "generation_batch_size": 2, # 每次处理 1 道题
    "max_new_tokens": 2048,

    # 稳定区域分析
    "num_metastable_sets": 3,
    "slow_eigenvalues": 8,

    # 固定点分析
    "fixed_point_candidates": 20,   # 最多保留多少个固定点候选位置
    "local_neighbors": 600,     # 每个候选点使用多少个附近状态进行局部拟合
    "local_ridge": 1e-3,        # 局部线性拟合的正则化强度
    "max_fixed_point_distance": 3.0,    # 限制拟合出的固定点离真实数据有多远

    # 数据划分 (动力学模型的训练和测试)
    "test_ratio": 0.2,  # 测试集比例
    "seed": 42,


    # 状态构造
    "delay": 1,     # 延迟状态=2, 表示每个动力学状态包含连续两个 Token 位置的状态
    "pca_dim_per_layer": 8, # 每层保留多少个 PCA 维度
    # PCA 校准轨迹数
    "pca_calibration_trajectories": 24,     # 用多少条轨迹拟合 PCA
    "pca_samples_per_trajectory": 64,       # 每条校准轨迹抽取多少个 Token 状态


    # 转移矩阵
    "num_regions": 200,     # 把降维后的状态空间划分成多少个区域
    "min_region_count": 5,  # 
    # 用于拟合标准化器和区域划分的样本数
    "partition_calibration_trajectories": 80,   # 用多少条轨迹拟合区域划分
    "partition_sample_per_trajectory": 256, # 每条校准轨迹抽取多少个状态用于拟合
    # sklearn 在 CPU 上运行
    "kmeans_batch_size": 512,   # KMeans 每次处理多少个样本


    # 固定点分析保留的状态对
    "fixed_point_samples_per_trajectory": 16,

    # 其他的降维工具
    "reducer": "lfads",     # "lfads", "nlgssm"
    "reducer_dim": 8,
    "reducer_epochs": 100,
    "reducer_batch_size": 4,
    "reducer_lr": 1e-3,
    "reducer_window": 256,

}



# ============================================================
# 2. 收集轨迹
# ============================================================


def collect_trajectories(data, model, tokenizer):

    if len(data) < CONFIG["num_questions"]:
        raise ValueError(
            f"数据只有 {len(data)} 道题，"
            f"但要求 {CONFIG['num_questions']} 道。"
        )

    # 固定随机种子，保证题目选择可复现
    rng = np.random.default_rng(CONFIG["seed"])

    selected_ids = rng.choice(
        len(data),
        size=CONFIG["num_questions"],
        replace=False,
    )

    samples = [
        data[int(i)]
        for i in selected_ids
    ]

    print("Selected questions:", len(samples))

    

    print("\nGenerating trajectories...")

    records = []

    batch_size = CONFIG["generation_batch_size"]
    n = CONFIG["num_rollouts"]

    for start in tqdm(
        range(0, len(samples), batch_size),
        desc="Generating",
        unit="batch",
    ):
        batch = samples[start:start + batch_size]

        results = generate_batch(
            batch,
            model,
            tokenizer,
            n=n,
        )

        if len(results) != len(batch):
            raise RuntimeError(
                "generate_batch 返回的题目数量不正确。"
            )

        for idx, result in enumerate(results):
            sample_input = result["input"]

            if len(result["outputs"]) != n:
                raise RuntimeError(
                    "某道题生成的回答数量不正确。"
                )

            for output in result["outputs"]:
                generated_ids = output["generated_token_ids"]

                if len(generated_ids) <= CONFIG["delay"]:
                    raise RuntimeError(
                        "生成序列太短，无法构造延迟状态。"
                    )

                records.append({
                    "question_id": start + idx,
                    "rollout_id": output["sample_id"],

                    # 与 extract_hidden_states() 的参数一致
                    "sample_input": sample_input,
                    "sample_output": {
                        "generated_token_ids": generated_ids,
                    },
                })

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    expected = len(samples) * n

    if len(records) != expected:
        raise RuntimeError(
            f"轨迹数量错误：{len(records)} != {expected}"
        )

    print("\n========== Collection Check ==========")
    print("Questions:", len(samples))
    print("Rollouts per question:", n)
    print("Total trajectories:", len(records))
    print("Expected trajectories:", expected)
    print("Collection check: PASSED")

    return records



# ============================================================
# 3. 按题目划分训练集和测试集
# ============================================================

def split_by_question(trajectories):
    question_ids = sorted({
        x["question_id"]
        for x in trajectories
    })

    rng = np.random.default_rng(CONFIG["seed"])
    rng.shuffle(question_ids)

    n_test = max(
        1,
        int(len(question_ids) * CONFIG["test_ratio"])
    )

    test_ids = set(question_ids[:n_test])

    train = [
        x for x in trajectories
        if x["question_id"] not in test_ids
    ]

    test = [
        x for x in trajectories
        if x["question_id"] in test_ids
    ]

    return train, test



# ============================================================
# 3. 提取 hidden state, PCA 降维
# ============================================================





# ============================================================
# 3. 降维方法大全
# ============================================================
from reducers import (
    fit_layerwise_lfads,
    fit_layerwise_nlgssm,
    transform_layerwise_sequences,
)

# 从训练轨迹中提取一批连续的 Hidden States，作为 LFADS 或 NLGSSM 的训练数据。
def collect_layer_sequences(records, model):
    rng = np.random.default_rng(CONFIG["seed"])

    n = min(
        CONFIG["pca_calibration_trajectories"],
        len(records),
    )

    selected = rng.choice(
        len(records),
        size=n,
        replace=False,
    )

    window = CONFIG["reducer_window"]

    layer_sequences = [
        [] for _ in range(29)
    ]

    for idx in tqdm(
        selected,
        desc="Collecting sequences",
    ):
        record = records[int(idx)]

        hidden = extract_hidden_states(
            record["sample_input"],
            record["sample_output"],
            model,
        )

        # [29, T, 1024]
        hidden = hidden.float().numpy()

        T = hidden.shape[1]

        if T < window:
            del hidden
            continue

        start = int(
            rng.integers(0, T - window + 1)
        )

        for layer in range(29):
            sequence = hidden[
                layer,
                start:start + window,
                :
            ].copy()

            layer_sequences[layer].append(
                sequence
            )

        del hidden

    for layer in range(29):
        if len(layer_sequences[layer]) < 2:
            raise RuntimeError(
                f"Layer {layer} 有效轨迹不足。"
            )

    return layer_sequences


def fit_advanced_reducer(train_records, model):
    layer_sequences = collect_layer_sequences(
        train_records,
      model,
    )

    method = CONFIG["reducer"]

    if method == "lfads":
        models = fit_layerwise_lfads(
            layer_sequences,
            latent_dim=CONFIG["reducer_dim"],
            epochs=CONFIG["reducer_epochs"],
            batch_size=CONFIG["reducer_batch_size"],
            learning_rate=CONFIG["reducer_lr"],
        )

    elif method == "nlgssm":
        models = fit_layerwise_nlgssm(
            layer_sequences,
            latent_dim=CONFIG["reducer_dim"],
            epochs=CONFIG["reducer_epochs"],
            batch_size=CONFIG["reducer_batch_size"],
            learning_rate=CONFIG["reducer_lr"],
        )

    else:
        raise ValueError(
            f"Unknown reducer: {method}"
        )

    del layer_sequences

    return models


def transform_records(records, model, reducer_models):
    latent_records = []

    for index, record in enumerate(
        tqdm(records, desc="Transforming trajectories")
    ):
        # 提取 Hidden States
        hidden = extract_hidden_states(
            record["sample_input"],
            record["sample_output"],
            model,
        )

        # 保持 [29, T, 1024]，不要交换维度
        hidden = hidden.float().numpy()

        # 转换为 [T, 29, reducer_dim]
        latent = transform_layerwise_sequences(
            hidden,
            reducer_models,
            method=CONFIG["reducer"],
        )

        latent_records.append({
            "question_id": record["question_id"],
            "rollout_id": record["rollout_id"],
            "latent_states": latent,
        })

        del hidden, latent

    return latent_records

# ============================================================
# last. main函数
# ============================================================


def main():
    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    # 1. 加载数据
    print("\nLoading GSM8K...")
    dataset = load_data(CONFIG["gsm8k_dir"])
    test_data = dataset["test"]

    # 2. 加载模型
    print("\nLoading model...")
    model, tokenizer = load_model(CONFIG["model_path"])
    model.eval()

    # 3. 生成轨迹
    print("\nCollecting trajectories...")
    records = collect_trajectories(
        test_data,
        model,
        tokenizer,
    )

    # 5. 拟合 LFADS 或 NLGSSM
    print("\nFitting reducer...")
    reducer_models = fit_advanced_reducer(
        records,
        model,
    )

    # 6. 转换
    print("\nTransforming all trajectories...")
    latents = transform_records(
        records,
        model,
        reducer_models,
    )

    # 8. 保存结果
    import pickle

    output_path = os.path.join(
        CONFIG["output_dir"],
        "latent_records.pkl",
    )

    results = {
        "latents": latents,
    }

    with open(output_path, "wb") as f:
        pickle.dump(results, f)

    # 9. 输出检查
    print("\n========== Final Check ==========")
    print("Train trajectories:", len(train_latents))
    print("Test trajectories:", len(test_latents))

    if train_latents:
        print(
            "Latent shape:",
            train_latents[0]["latent_states"].shape,
        )

    print("Saved to:", output_path)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()



