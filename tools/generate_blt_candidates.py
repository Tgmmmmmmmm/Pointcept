import numpy as np
import itertools


def generate_blt_candidates(n):
    """
    生成满足块下三角(BLT)约束且可逆的二值候选矩阵集合 A_{BLT}。
    为方便演示，此处生成对角线全为 1 的下三角二值矩阵。
    这种矩阵在 GF(2) 上绝对可逆，且符合 BLT 结构的特例。
    """
    candidates = []
    # 严格下三角区域的元素个数
    num_lower_elements = n * (n - 1) // 2

    # 使用 itertools 生成所有可能的 0/1 组合
    for combo in itertools.product([0, 1], repeat=num_lower_elements):
        mat = np.eye(n, dtype=int)
        idx = 0
        for i in range(1, n):
            for j in range(i):
                mat[i, j] = combo[idx]
                idx += 1
        candidates.append(mat)
    return candidates


def matrix_hamming_distance(A, A_prime):
    """
    计算两个二值矩阵之间的 Hamming 距离，对应公式 (2)。
    即 popcount(A XOR A')
    """
    return np.sum(A != A_prime)


def build_pattern_set(n, R):
    """
    基于最大最小准则构造规则集合，对应公式 (4)。
    :param n: 矩阵的维度大小
    :param R: 需要提取的规则总数
    :return: 选出的规则矩阵列表
    """
    # 1. 构造候选矩阵集合
    candidates = generate_blt_candidates(n)

    # 2. 初始化：取 A_1 = I 作为基准规则
    A_1 = np.eye(n, dtype=int)
    selected_set = [A_1]

    # 从候选集合中移除初始单位阵
    remaining = [mat for mat in candidates if not np.array_equal(mat, A_1)]

    # 3. 按照最大最小准则迭代选取第 2 到第 R 个矩阵
    for r in range(1, R):
        if not remaining:
            print("警告：候选池已耗尽。")
            break

        maximin_dist = -1
        best_idx = -1

        # 遍历 \mathcal{A}_{BLT} \setminus \mathcal{S}_{r-1}
        for idx, A in enumerate(remaining):
            # 计算 min_{A' \in S_{r-1}} D_mat(A, A')
            min_dist = min(
                matrix_hamming_distance(A, A_prime) for A_prime in selected_set
            )

            # 选取使最小距离最大化的 A
            if min_dist > maximin_dist:
                maximin_dist = min_dist
                best_idx = idx

        # 将选出的最优规则加入已选集合 S_{r}，并从候选池移除
        best_A = remaining.pop(best_idx)
        selected_set.append(best_A)

    return selected_set


# ==========================================
# 测试与输出打印
# ==========================================
if __name__ == "__main__":
    # 参数设置：生成 4x4 的矩阵，挑选出差异最大的 5 条规则
    N = 4
    R = 5

    print(f"=== 开始构造多视角规则集合 ===")
    print(f"矩阵维度 n = {N}，目标规则数 R = {R}\n")

    rule_set = build_pattern_set(N, R)

    for i, rule in enumerate(rule_set):
        print(f"规则 A_{i+1}:")
        print(rule)
        if i == 0:
            print("(初始化基准规则，单位阵)\n")
        else:
            # 回溯打印一下该矩阵被选中时的最小 Hamming 距离，以验证算法有效性
            dist = min(matrix_hamming_distance(rule, prev) for prev in rule_set[:i])
            print(f"(加入 S_{i} 时与已有规则的最小 Hamming 距离 D_mat = {dist})\n")
