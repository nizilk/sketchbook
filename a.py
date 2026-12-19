
# main_dynamics.py

import os
import glob
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import mean_squared_error

from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigs
from scipy.linalg import solve


# ============================================================
# 0. 导入你已有的三个函数
# ============================================================

# 按你自己的文件名修改这一行。
from your_existing_code import (
    load_model,
    generate,
    extract_hidden_state,
)


# ============================================================
# 1. 实验配置
# ============================================================

CONFIG = {
    "model_path": "/data0/wangleyan/workplace/models/Qwen3-0.6B",

    # GSM8K 本地 parquet 文件目录
    "gsm8k_dir": "/data0/wangleyan/workplace/datasets/gsm8k",

    "output_dir": "./dynamics_results",

    # 轨迹采集
    "num_questions": 200,
    "num_rollouts": 10,
    "max_new_tokens": 2048,

    # 状态构造
    "delay": 2,
    "pca_dim_per_layer": 8,

    # 转移矩阵
    "num_regions": 200,
    "min_region_count": 5,

    # 稳定区域分析
    "num_metastable_sets": 3,
    "slow_eigenvalues": 8,

    # 固定点分析
    "fixed_point_candidates": 20,
    "local_neighbors": 600,
    "local_ridge": 1e-3,
    "max_fixed_point_distance": 3.0,

    # 数据划分
    "test_ratio": 0.2,
    "seed": 42,
}


# ============================================================
# 2. 适配你已有的函数
# ============================================================

def call_generate(model, tokenizer, question):
    """
    适配已有 generate()。

    约定返回：
    [
        {"generated_ids": [...]},
        ...
    ]

    如果你的 generate() 返回字段不同，
    只修改这个函数。
    """

    outputs = generate(
        model,
        tokenizer,
        question,
        n=CONFIG["num_rollouts"],
        max_new_tokens=CONFIG["max_new_tokens"],
    )

    result = []

    for item in outputs:
        if isinstance(item, dict):
            ids = item["generated_ids"]
        else:
            ids = item

        if isinstance(ids, torch.Tensor):
            ids = ids.detach().cpu().tolist()

        result.append({
            "generated_ids": ids
        })

    return result


def call_extract_hidden(
    model,
    tokenizer,
    question,
    generated_ids,
):
    """
    适配已有 extract_hidden_state()。

    要求返回：
        [29, T, 1024]

    T 必须对应生成部分的 Token 位置。
    """

    hidden = extract_hidden_state(
        model,
        tokenizer,
        question,
        generated_ids,
    )

    if isinstance(hidden, torch.Tensor):
        hidden = hidden.detach().cpu().numpy()

    hidden = np.asarray(hidden, dtype=np.float32)

    if hidden.ndim != 3:
        raise ValueError(
            f"Hidden States 必须是三维数组，实际为 {hidden.shape}"
        )

    if hidden.shape[0] != 29:
        raise ValueError(
            f"预期 29 个层级，实际为 {hidden.shape[0]}"
        )

    return hidden


# ============================================================
# 3. 读取 GSM8K test
# ============================================================

def load_test_questions(data_dir):
    files = glob.glob(
        os.path.join(data_dir, "**", "*.parquet"),
        recursive=True,
    )

    if not files:
        raise FileNotFoundError(
            f"没有在 {data_dir} 中找到 parquet 文件"
        )

    frames = []

    for file in files:
        frame = pd.read_parquet(file)

        if "question" in frame.columns:
            frames.append(frame)

    if not frames:
        raise ValueError("Parquet 文件中没有 question 字段")

    data = pd.concat(
        frames,
        ignore_index=True,
    )

    # 避免误把 train split 混入。
    # 如果本地目录同时包含 train/test，
    # 应在这里根据文件名筛选 test 文件。
    data = data.drop_duplicates(
        subset=["question"]
    ).reset_index(drop=True)

    return data


# ============================================================
# 4. 采集真实轨迹
# ============================================================

def collect_trajectories(
    model,
    tokenizer,
    questions,
):
    trajectories = []

    for question_id, question in enumerate(questions):
        print(
            f"[Collect] question {question_id + 1}/{len(questions)}"
        )

        outputs = call_generate(
            model,
            tokenizer,
            question,
        )

        for rollout_id, output in enumerate(outputs):
            generated_ids = output["generated_ids"]

            if len(generated_ids) < CONFIG["delay"] + 2:
                continue

            hidden = call_extract_hidden(
                model,
                tokenizer,
                question,
                generated_ids,
            )

            # Hidden States: [29, T, 1024]
            # 转成 [T, 29, 1024]
            hidden = np.transpose(
                hidden,
                (1, 0, 2),
            )

            if hidden.shape[0] != len(generated_ids):
                raise ValueError(
                    "Hidden State Token 数与 generated_ids 不一致。"
                    "请检查 extract_hidden_state() 的位置对齐。"
                )

            trajectories.append({
                "question_id": question_id,
                "rollout_id": rollout_id,
                "states": hidden,
                "generated_ids": generated_ids,
            })

    return trajectories


# ============================================================
# 5. 按题目划分训练集和测试集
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
# 6. 每层独立 PCA
# ============================================================

def fit_layerwise_pca(train_trajectories):
    num_layers = train_trajectories[0]["states"].shape[1]
    pca_models = []

    for layer in range(num_layers):
        samples = []

        for trajectory in train_trajectories:
            samples.append(
                trajectory["states"][:, layer, :]
            )

        samples = np.concatenate(
            samples,
            axis=0,
        )

        pca = PCA(
            n_components=CONFIG["pca_dim_per_layer"],
            random_state=CONFIG["seed"],
        )

        pca.fit(samples)
        pca_models.append(pca)

        print(
            f"[PCA] Layer {layer}: "
            f"explained variance = "
            f"{pca.explained_variance_ratio_.sum():.4f}"
        )

    return pca_models


def transform_trajectories(
    trajectories,
    pca_models,
):
    transformed = []

    for trajectory in trajectories:
        x = trajectory["states"]

        # [T, 29, 1024]
        T, L, H = x.shape

        y = np.zeros(
            (
                T,
                L,
                CONFIG["pca_dim_per_layer"],
            ),
            dtype=np.float32,
        )

        for layer, pca in enumerate(pca_models):
            y[:, layer, :] = pca.transform(
                x[:, layer, :]
            )

        transformed.append({
            "question_id": trajectory["question_id"],
            "rollout_id": trajectory["rollout_id"],
            "states": y,
        })

    return transformed


# ============================================================
# 7. 构造 Token 时间延迟状态
# ============================================================

def make_delay_pairs(trajectories, delay):
    current = []
    next_state = []
    question_ids = []

    for trajectory in trajectories:
        x = trajectory["states"]

        for t in range(delay - 1, len(x) - 1):
            z = x[t-delay+1:t+1]
            z_next = x[t-delay+2:t+2]

            current.append(z)
            next_state.append(z_next)
            question_ids.append(
                trajectory["question_id"]
            )

    return (
        np.asarray(current, dtype=np.float32),
        np.asarray(next_state, dtype=np.float32),
        np.asarray(question_ids),
    )


# ============================================================
# 8. 状态空间标准化
# ============================================================

def flatten_states(z):
    """
    仅为了数值计算转换成向量。

    原始数据仍保留：
        [delay, layer, component]

    每个位置的含义不变。
    """

    return z.reshape(len(z), -1)


def fit_scaler(z_train):
    scaler = StandardScaler()

    scaler.fit(
        flatten_states(z_train)
    )

    return scaler


def transform_pairs(z, z_next, scaler):
    a = scaler.transform(
        flatten_states(z)
    )

    b = scaler.transform(
        flatten_states(z_next)
    )

    return a, b


# ============================================================
# 9. 建立 Ulam 转移矩阵
# ============================================================

def build_transition_operator(
    train_states,
    train_next,
    n_regions,
):
    """
    用真实相邻状态建立区域转移矩阵。

    每一行：
        当前区域

    每一列：
        下一时刻区域
    """

    partition = MiniBatchKMeans(
        n_clusters=n_regions,
        random_state=CONFIG["seed"],
        batch_size=2048,
        n_init=10,
        max_iter=500,
    )

    source = partition.fit_predict(
        train_states
    )

    target = partition.predict(
        train_next
    )

    counts = np.zeros(
        (n_regions, n_regions),
        dtype=np.float64,
    )

    np.add.at(
        counts,
        (source, target),
        1,
    )

    region_counts = counts.sum(axis=1)

    valid = (
        region_counts >= CONFIG["min_region_count"]
    )

    # 只保留有足够观测的区域。
    valid_ids = np.where(valid)[0]

    if len(valid_ids) < 2:
        raise RuntimeError(
            "有效区域太少。请增加轨迹数量或减少区域数量。"
        )

    counts_valid = counts[
        np.ix_(valid_ids, valid_ids)
    ]

    # 对没有足够观测的目标区域不做虚构。
    row_sum = counts_valid.sum(
        axis=1,
        keepdims=True,
    )

    P = np.divide(
        counts_valid,
        row_sum,
        out=np.zeros_like(counts_valid),
        where=row_sum > 0,
    )

    # 再次检查行和。
    usable_rows = P.sum(axis=1) > 0

    P = P[usable_rows][:, usable_rows]
    valid_ids = valid_ids[usable_rows]

    P = P / P.sum(axis=1, keepdims=True)

    return P, partition, valid_ids, region_counts


# ============================================================
# 10. 计算稳态分布
# ============================================================

def calculate_stationary_distribution(P):
    """
    求解：
        pi = pi P

    使用幂迭代。
    """

    n = P.shape[0]

    pi = np.ones(n) / n

    for iteration in range(100000):
        new_pi = pi @ P

        if np.linalg.norm(new_pi - pi, ord=1) < 1e-12:
            pi = new_pi
            break

        pi = new_pi

    pi = np.maximum(pi, 0)
    pi /= pi.sum()

    return pi, iteration + 1


# ============================================================
# 11. 分析慢变化结构
# ============================================================

def calculate_slow_modes(P):
    n = P.shape[0]
    k = min(CONFIG["slow_eigenvalues"], n - 2)

    if k < 1:
        return None, None

    values, vectors = eigs(
        csr_matrix(P),
        k=k,
        which="LM",
    )

    order = np.argsort(-np.abs(values))

    return values[order], vectors[:, order]

# ============================================================
# 12. 从慢变化模式中寻找长期停留区域
# ============================================================

def identify_metastable_sets(
    P,
    stationary,
    eigenvectors,
    num_sets,
):
    """
    用慢变化特征向量建立区域分组。

    这一步是候选亚稳态识别。
    不是单凭分组结果就宣称发现吸引子。
    """

    from sklearn.cluster import KMeans

    if eigenvectors is None:
        raise RuntimeError("没有可用的慢变化特征向量")

    # 去掉第一个稳态模式。
    modes = np.real(
        eigenvectors[:, 1:num_sets]
    )

    if modes.shape[1] == 0:
        raise RuntimeError("可用慢变化模式不足")

    # 按稳态概率加权。
    weights = np.sqrt(
        np.maximum(stationary, 1e-12)
    )

    features = modes * weights[:, None]

    labels = KMeans(
        n_clusters=num_sets,
        random_state=CONFIG["seed"],
        n_init=20,
    ).fit_predict(features)

    sets = []

    for group in range(num_sets):
        ids = np.where(labels == group)[0]

        if len(ids) == 0:
            continue

        mass = stationary[ids].sum()

        sets.append({
            "label": group,
            "region_ids": ids,
            "stationary_mass": float(mass),
        })

    sets.sort(
        key=lambda x: x["stationary_mass"],
        reverse=True,
    )

    return sets


# ============================================================
# 13. 计算到达概率
# ============================================================

def calculate_committor(
    P,
    set_A,
    set_B,
):
    """
    计算：
        q_i = P(先进入 A 而不是 B | 当前在 i)

    A 的边界值为 1。
    B 的边界值为 0。
    """

    n = P.shape[0]

    A = np.asarray(set_A, dtype=int)
    B = np.asarray(set_B, dtype=int)

    boundary = np.unique(
        np.concatenate([A, B])
    )

    interior = np.setdiff1d(
        np.arange(n),
        boundary,
    )

    q = np.zeros(n)
    q[A] = 1.0
    q[B] = 0.0

    if len(interior) == 0:
        return q

    P_ii = P[
        np.ix_(interior, interior)
    ]

    P_ia = P[
        np.ix_(interior, A)
    ]

    M = np.eye(len(interior)) - P_ii
    rhs = P_ia.sum(axis=1)

    q[interior] = solve(
        M,
        rhs,
        assume_a="gen",
    )

    return np.clip(q, 0.0, 1.0)


# ============================================================
# 14. 平均漂移模型：局部固定点分析
# ============================================================

def fit_local_fixed_point(
    states,
    next_states,
    candidate_index,
    neighbors=600,
    ridge=1e-3,
):
    """
    在候选状态附近拟合：

        delta = c + J (z - z0)

    固定点近似满足：

        c + J (z* - z0) = 0

    因此：

        z* - z0 = -pinv(J)c

    再检查离数据中心的距离。
    """

    z0 = states[candidate_index]

    nn = NearestNeighbors(
        n_neighbors=min(neighbors, len(states)),
        algorithm="brute",
        metric="euclidean",
    )

    nn.fit(states)

    distances, ids = nn.kneighbors(
        z0.reshape(1, -1)
    )

    ids = ids[0]

    local_x = states[ids] - z0
    local_y = next_states[ids] - states[ids]

    # 局部加权回归。
    scale = np.median(distances[0]) + 1e-8

    weights = np.exp(
        -(distances[0] ** 2) / (2 * scale ** 2)
    )

    sqrt_w = np.sqrt(weights)[:, None]

    X = np.concatenate(
        [
            np.ones((len(ids), 1)),
            local_x,
        ],
        axis=1,
    )

    Xw = X * sqrt_w
    Yw = local_y * sqrt_w

    reg = ridge * np.eye(X.shape[1])
    reg[0, 0] = 0.0

    coef = np.linalg.solve(
        Xw.T @ Xw + reg,
        Xw.T @ Yw,
    )

    c = coef[0]
    J = coef[1:].T

    # 求平均漂移为零的位置。
    displacement = np.linalg.lstsq(
        J,
        -c,
        rcond=1e-6,
    )[0]

    fixed = z0 + displacement

    distance = np.linalg.norm(displacement)

    # 离散平均映射的局部 Jacobian。
    J_map = np.eye(J.shape[0]) + J

    eigenvalues = np.linalg.eigvals(J_map)
    spectral_radius = np.max(
        np.abs(eigenvalues)
    )

    return {
        "fixed_point": fixed,
        "distance_from_data": float(distance),
        "drift_at_candidate": float(np.linalg.norm(c)),
        "jacobian": J_map,
        "eigenvalues": eigenvalues,
        "spectral_radius": float(spectral_radius),
        "locally_stable": bool(spectral_radius < 1.0),
    }


def find_fixed_point_candidates(
    states,
    next_states,
):
    """
    先计算每个真实状态附近的平均漂移大小。
    从漂移较小的状态中选择候选点。
    """

    drift = next_states - states

    drift_norm = np.linalg.norm(
        drift,
        axis=1,
    )

    order = np.argsort(drift_norm)

    count = min(
        CONFIG["fixed_point_candidates"],
        len(order),
    )

    candidates = []

    for idx in order[:count]:
        result = fit_local_fixed_point(
            states,
            next_states,
            candidate_index=int(idx),
            neighbors=CONFIG["local_neighbors"],
            ridge=CONFIG["local_ridge"],
        )

        result["candidate_index"] = int(idx)

        result["accepted"] = (
            result["distance_from_data"]
            <= CONFIG["max_fixed_point_distance"]
        )

        candidates.append(result)

    return candidates


# ============================================================
# 15. 测试集上的一步转移检验
# ============================================================

def evaluate_transition_operator(
    test_states,
    test_next,
    partition,
    valid_ids,
    P,
):
    """
    检查测试轨迹中的真实区域转移，
    是否在训练转移矩阵中有支持。
    """

    source = partition.predict(test_states)
    target = partition.predict(test_next)

    mapping = {
        old: new
        for new, old in enumerate(valid_ids)
    }

    total = 0
    supported = 0

    for i, j in zip(source, target):
        if i not in mapping or j not in mapping:
            continue

        a = mapping[i]
        b = mapping[j]

        total += 1

        if P[a, b] > 0:
            supported += 1

    return {
        "test_transitions": int(total),
        "supported_transitions": int(supported),
        "support_rate": (
            float(supported / total)
            if total else 0.0
        ),
    }


# ============================================================
# 16. 保存分析结果
# ============================================================

def save_results(
    output_dir,
    stationary,
    eigenvalues,
    metastable_sets,
    committor,
    fixed_points,
    diagnostics,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        output_dir / "stationary_distribution.npy",
        stationary,
    )

    np.save(
        output_dir / "committor.npy",
        committor,
    )

    if eigenvalues is not None:
        np.save(
            output_dir / "slow_eigenvalues.npy",
            eigenvalues,
        )

    fixed_summary = []

    for item in fixed_points:
        fixed_summary.append({
            "candidate_index": item["candidate_index"],
            "distance_from_data": item["distance_from_data"],
            "drift_at_candidate": item["drift_at_candidate"],
            "spectral_radius": item["spectral_radius"],
            "locally_stable": item["locally_stable"],
            "accepted": item["accepted"],
        })

    set_summary = []

    for item in metastable_sets:
        set_summary.append({
            "label": item["label"],
            "stationary_mass": item["stationary_mass"],
            "num_regions": len(item["region_ids"]),
        })

    result = {
        "diagnostics": diagnostics,
        "metastable_sets": set_summary,
        "fixed_points": fixed_summary,
    }

    with open(
        output_dir / "summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            result,
            f,
            indent=2,
            ensure_ascii=False,
        )


# ============================================================
# 17. 主函数
# ============================================================

def main():
    random.seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    os.environ["CUDA_VISIBLE_DEVICES"] = "2"

    output_dir = Path(CONFIG["output_dir"])
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n========== 1. Load GSM8K ==========")

    data = load_test_questions(
        CONFIG["gsm8k_dir"]
    )

    data = data.sample(
        n=min(
            CONFIG["num_questions"],
            len(data),
        ),
        random_state=CONFIG["seed"],
    ).reset_index(drop=True)

    questions = data["question"].tolist()

    print("Questions:", len(questions))

    print("\n========== 2. Load Model ==========")

    model, tokenizer = load_model()

    model.eval()

    print("\n========== 3. Collect Trajectories ==========")

    trajectories = collect_trajectories(
        model,
        tokenizer,
        questions,
    )

    print("Trajectories:", len(trajectories))

    # 保存原始轨迹。
    np.savez_compressed(
        output_dir / "raw_trajectory_metadata.npz",
        question_ids=np.asarray([
            x["question_id"] for x in trajectories
        ]),
        rollout_ids=np.asarray([
            x["rollout_id"] for x in trajectories
        ]),
        lengths=np.asarray([
            len(x["states"]) for x in trajectories
        ]),
    )

    print("\n========== 4. Split by Question ==========")

    train_raw, test_raw = split_by_question(
        trajectories
    )

    print(
        "Train trajectories:",
        len(train_raw),
    )

    print(
        "Test trajectories:",
        len(test_raw),
    )

    print("\n========== 5. Layer-wise PCA ==========")

    pca_models = fit_layerwise_pca(
        train_raw
    )

    train = transform_trajectories(
        train_raw,
        pca_models,
    )

    test = transform_trajectories(
        test_raw,
        pca_models,
    )

    print("\n========== 6. Build Delay States ==========")

    Z_train, Z_train_next, _ = make_delay_pairs(
        train,
        CONFIG["delay"],
    )

    Z_test, Z_test_next, _ = make_delay_pairs(
        test,
        CONFIG["delay"],
    )

    print("Train pairs:", len(Z_train))
    print("Test pairs:", len(Z_test))
    print("State tensor:", Z_train.shape[1:])

    print("\n========== 7. Standardize States ==========")

    scaler = fit_scaler(Z_train)

    A_train, B_train = transform_pairs(
        Z_train,
        Z_train_next,
        scaler,
    )

    A_test, B_test = transform_pairs(
        Z_test,
        Z_test_next,
        scaler,
    )

    print("\n========== 8. Build Transition Operator ==========")

    P, partition, valid_ids, region_counts = (
        build_transition_operator(
            A_train,
            B_train,
            CONFIG["num_regions"],
        )
    )

    print("Transition matrix:", P.shape)

    print("\n========== 9. Stationary Distribution ==========")

    stationary, iterations = (
        calculate_stationary_distribution(P)
    )

    print("Power iterations:", iterations)
    print("Stationary sum:", stationary.sum())

    print("\n========== 10. Slow Modes ==========")

    eigenvalues, eigenvectors = calculate_slow_modes(
        P
    )

    print("Slow eigenvalues:")
    print(eigenvalues)

    print("\n========== 11. Metastable Sets ==========")

    metastable_sets = identify_metastable_sets(
        P,
        stationary,
        eigenvectors,
        CONFIG["num_metastable_sets"],
    )

    for item in metastable_sets:
        print(
            "Set:",
            item["label"],
            "mass:",
            item["stationary_mass"],
            "regions:",
            len(item["region_ids"]),
        )

    print("\n========== 12. Committor ==========")

    if len(metastable_sets) >= 2:
        set_A = metastable_sets[0]["region_ids"]
        set_B = metastable_sets[1]["region_ids"]

        committor = calculate_committor(
            P,
            set_A,
            set_B,
        )
    else:
        committor = np.full(
            P.shape[0],
            np.nan,
        )

    print(
        "Committor range:",
        np.nanmin(committor),
        np.nanmax(committor),
    )

    print("\n========== 13. Fixed Point Analysis ==========")

    fixed_points = find_fixed_point_candidates(
        A_train,
        B_train,
    )

    for i, item in enumerate(fixed_points):
        print(
            f"Candidate {i}:",
            "accepted =", item["accepted"],
            "distance =", item["distance_from_data"],
            "spectral radius =", item["spectral_radius"],
            "stable =", item["locally_stable"],
        )

    print("\n========== 14. Test Transition Support ==========")

    diagnostics = evaluate_transition_operator(
        A_test,
        B_test,
        partition,
        valid_ids,
        P,
    )

    print(diagnostics)

    print("\n========== 15. Save Results ==========")

    save_results(
        output_dir,
        stationary,
        eigenvalues,
        metastable_sets,
        committor,
        fixed_points,
        diagnostics,
    )

    print("\nExperiment completed.")
    print("Results:", output_dir.resolve())


if __name__ == "__main__":
    main()
