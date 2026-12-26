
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

from eval import evaluate_reconstruction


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
    # 每道题最多抽取多少条轨迹用于拟合
    "reducer_fit_rollouts_per_question": 2,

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
    "reducer_batch_size": 1,
    "reducer_lr": 1e-3,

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


def select_reducer_fit_records(records):
    rng = np.random.default_rng(CONFIG["seed"])

    grouped = {}

    for record in records:
        qid = record["question_id"]
        grouped.setdefault(qid, []).append(record)

    fit_records = []
    remaining_records = []

    max_rollouts = CONFIG[
        "reducer_fit_rollouts_per_question"
    ]

    for qid in sorted(grouped):
        group = grouped[qid]

        order = rng.permutation(len(group))

        n_fit = min(max_rollouts, len(group))

        fit_indices = set(order[:n_fit].tolist())

        for i, record in enumerate(group):
            if i in fit_indices:
                fit_records.append(record)
            else:
                remaining_records.append(record)

    print("Total questions:", len(grouped))
    print("Fit trajectories:", len(fit_records))
    print("Remaining trajectories:", len(remaining_records))

    return fit_records, remaining_records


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
    )

    # 4. 选择拟合用的轨迹
    fit_records, remaining_records = (
        select_reducer_fit_records(records)
    )

    _, test_seq = split_by_question(remaining_records)

    # 5. 只提取拟合轨迹的 Hidden States
    print("\nExtracting fit Hidden States...")
    fit_hidden_records = extract_fit_hidden_states(
        fit_records,
        model,
    )

    # 5.5. 释放 Qwen，给 Reducer 训练腾出显存
    print("\nReleasing Qwen model...")
    del model
    del tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    # 6. 拟合 LFADS 或 NLGSSM
    print("\nFitting reducer...")
    reducer_models = fit_advanced_reducer(
        fit_hidden_records
    )

    # 7. 转换已经提取过的拟合轨迹
    print("\nTransforming fit trajectories...")

    latent_records = []

    for item in tqdm(
        fit_hidden_records,
        desc="Transforming fit trajectories",
    ):

        result = transform_one_record(
            item["record"],
            item["hidden"],
            reducer_models,
        )

        latent_records.append(result)

    # 8. 释放拟合阶段的 Hidden States
    del fit_hidden_records

    # 9. 重新加载 Qwen
    print("\nReloading Qwen model...")
    model, tokenizer = load_model(CONFIG["model_path"])
    model.eval()

    # 9. 剩余轨迹：提取一条，立即转换一条
    print("\nExtracting and transforming remaining trajectories...")

    for record in tqdm(
        remaining_records,
        desc="Remaining trajectories",
    ):

        hidden = extract_hidden_states(
            record["sample_input"],
            record["sample_output"],
            model,
        )

        result = transform_one_record(
            record,
            hidden,
            reducer_models,
        )

        latent_records.append(result)

        del hidden
        gc.collect()

    # 10. 保存全部 Latent States
    # import pickle

    # output_path = os.path.join(
    #     CONFIG["output_dir"],
    #     "latent_records.pkl",
    # )

    # with open(output_path, "wb") as f:
    #     pickle.dump(latent_records, f)

    print("\n========== Final Check ==========")

    print("Total trajectories:", len(latent_records))

    if latent_records:
        print(
            "Latent shape:",
            latent_records[0]["latent_states"].shape,
        )

    # print("Saved to:", output_path)

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()



