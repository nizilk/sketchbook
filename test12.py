
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import gc
import torch
import numpy as np
from tqdm import tqdm

from extract import (
    load_data,
    load_model,
    generate_batch,
    extract_hidden_states,
)

import joblib
from sklearn.decomposition import PCA

# ============================================================
# 1. 实验配置
# ============================================================

CONFIG = {
    "model_path": "/data0/wangleyan/workplace/models/Qwen3-0.6B",
    "gsm8k_dir": "/data0/wangleyan/workplace/data/gsm8k/main",
    "output_dir": "./dynamics_results",

    # 轨迹采集_训练数据
    "num_questions": 10,   # 使用 200 道题目
    "eval_num_questions": 5,  # 测试集尺寸
    "num_rollouts": 2,     # 每道题生成 10 条回答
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


    "seed": 42,

    # 状态构造
    # "delay": 1,     # 延迟状态=2, 表示每个动力学状态包含连续两个 Token 位置的状态
    # "pca_dim_per_layer": 8, # 每层保留多少个 PCA 维度
    # PCA 校准轨迹数
    # "pca_calibration_trajectories": 24,     # 用多少条轨迹拟合 PCA
    # "pca_samples_per_trajectory": 64,       # 每条校准轨迹抽取多少个 Token 状态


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
    "reducer_epochs": 5,
    "reducer_batch_size": 4,
    "reducer_lr": 1e-3,

    "lfads_checkpoint": "./dynamics_results/lfads_models.pt",
    "reducer_kl_warmup_epochs": 2,

    "pca_checkpoint": "./dynamics_results/pca_models.pkl",
}



# ============================================================
# 2. 收集轨迹
# ============================================================


def collect_trajectories(data, model, tokenizer, size=None, exclude_question_ids=None,):

    # 固定随机种子，保证题目选择可复现
    rng = np.random.default_rng(CONFIG["seed"])

    available_ids = np.arange(len(data))
    # 排除训练题目。
    if exclude_question_ids is not None:
        available_ids = np.array([
            qid for qid in available_ids
            if qid not in exclude_question_ids
        ])

    if len(available_ids) < size:
        raise ValueError(
            f"数据只有 {len(available_ids)} 道题，"
            f"但要求 {size} 道。"
        )

    if size:
        selected_ids = rng.choice(
            available_ids,
            size=size,
            replace=False,
        )

        samples = [
            data[int(i)]
            for i in selected_ids
        ]
    else:
        samples = data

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
        batch = [
            samples[i]
            for i in range(start, min(start + batch_size, len(samples)))
        ]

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
                    "question_id": int(selected_ids[start + idx]),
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
# 3. 提取 hidden state, PCA 降维
# ============================================================





# ============================================================
# 3. 降维方法大全
# ============================================================
from reducers import (
    fit_layerwise_lfads,
    fit_layerwise_nlgssm,
    transform_layerwise_sequences,
    save_layerwise_lfads,
)

# 从训练轨迹中选一批连续的 Hidden States，按layer重新组织，作为 LFADS 或 NLGSSM 的训练数据。
def collect_layer_sequences(hidden_states):
    """
    输入：
        已经提取好的完整 Hidden States。

    输出：
        29 个 Layer 的完整轨迹列表。
    """
    num_layers = hidden_states[0]["hidden"].shape[0]
    layer_sequences = [[] for _ in range(num_layers)]

    for state in tqdm( hidden_states, desc="Collecting layer sequences", ):

        # [29, T, 1024]
        for layer in range(num_layers):
            sequence = state["hidden"][layer].numpy()
            layer_sequences[layer].append(sequence)

    return layer_sequences


# 训练拟合
def fit_advanced_reducer(hidden_states):

    layer_sequences = collect_layer_sequences(
        hidden_states
    )

    method = CONFIG["reducer"]

    if method == "lfads":
        models = fit_layerwise_lfads(
            layer_sequences,
            latent_dim=CONFIG["reducer_dim"],
            epochs=CONFIG["reducer_epochs"],
            batch_size=CONFIG["reducer_batch_size"],
            learning_rate=CONFIG["reducer_lr"],
            kl_warmup_epochs=CONFIG["reducer_kl_warmup_epochs"],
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




def extract_fit_hidden_states(records, model):

    hidden_records = []

    for record in tqdm(
        records,
        desc="Extracting fit Hidden States",
    ):

        hidden = extract_hidden_states(
            record["sample_input"],
            record["sample_output"],
            model,
        )

        hidden_records.append({
            "record": record,
            "hidden": hidden,
        })

    return hidden_records



def fit_layerwise_pca(hidden_records):
    num_layers = hidden_records[0]["hidden"].shape[0]
    pca_models = []

    for layer in range(num_layers):
        sequences = [
            item["hidden"][layer].float().numpy()
            for item in hidden_records
        ]

        all_states = np.concatenate(sequences, axis=0)

        train_mean = all_states.mean(axis=0)
        train_std = all_states.std(axis=0)
        train_std = np.maximum(train_std, 1e-6)

        normalized = (
            all_states - train_mean
        ) / train_std

        if len(normalized) < CONFIG["reducer_dim"]:
            raise ValueError(
                f"Layer {layer}: not enough PCA samples."
            )

        pca = PCA(
            n_components=CONFIG["reducer_dim"],
            svd_solver="randomized",
            random_state=CONFIG["seed"],
        )

        pca.fit(normalized)

        pca_models.append({
            "pca": pca,
            "mean": train_mean,
            "std": train_std,
        })

        print(
            f"PCA Layer {layer}: "
            f"explained variance="
            f"{pca.explained_variance_ratio_.sum():.4f}"
        )

        del sequences, all_states, normalized

    return pca_models



def transform_one_record(record, hidden, reducer_models):

    hidden_np = hidden.float().numpy()

    latent = transform_layerwise_sequences(
        hidden_np,
        reducer_models,
        method=CONFIG["reducer"],
    )

    return {
        "question_id": record["question_id"],
        "rollout_id": record["rollout_id"],
        "latent_states": latent,
    }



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
        size=CONFIG["num_questions"],
    )

    # 4. 只提取拟合轨迹的 Hidden States
    print("\nExtracting fit Hidden States...")
    hidden_records = extract_fit_hidden_states(
        records,
        model,
    )

    # 4.5 拟合PCA
    print("\nFitting PCA baseline...")
    pca_models = fit_layerwise_pca(hidden_records)
    joblib.dump(
        pca_models,
        CONFIG["pca_checkpoint"],
    )
    print("PCA models saved:", CONFIG["pca_checkpoint"])
    del pca_models

    # 5. Save training question information.
    training_question_ids = sorted({
        record["question_id"]
        for record in records
    })

    # 5.5. 释放 Qwen，给 Reducer 训练腾出显存
    print("\nReleasing Qwen model...")
    del model
    del tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    # 6. 拟合 LFADS 或 NLGSSM
    print("\nFitting reducer...")
    reducer_models = fit_advanced_reducer(
        hidden_records
    )

    # 7. 保存所有 LFADS models.
    metadata = {
        "training_question_ids": training_question_ids,
        "num_questions": len(training_question_ids),
        "num_rollouts": CONFIG["num_rollouts"],
        "num_trajectories": len(records),
        "latent_dim": CONFIG["reducer_dim"],
        "epochs": CONFIG["reducer_epochs"],
        "batch_size": CONFIG["reducer_batch_size"],
        "kl_warmup_epochs": CONFIG["reducer_kl_warmup_epochs"],
    }

    save_layerwise_lfads(
        reducer_models,
        CONFIG["lfads_checkpoint"],
        metadata=metadata,
    )

    # 8. 释放训练数据
    del hidden_records
    del reducer_models
    del records

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n========== Training Complete ==========")
    print("Model:", CONFIG["lfads_checkpoint"])
    print("Questions:", metadata["num_questions"])
    print("Trajectories:", metadata["num_trajectories"])
    print("Layers:", 29)
    print("Latent dimension:", CONFIG["reducer_dim"])



if __name__ == "__main__":
    main()



