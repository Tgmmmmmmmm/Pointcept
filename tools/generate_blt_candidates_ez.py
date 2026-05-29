import numpy as np
import itertools
import random


def get_invertible_3x3_blocks():
    """
    生成所有在 GF(2) 上可逆的 3x3 二值矩阵（共 168 个）。
    """
    blocks = []
    # 遍历 512 种可能的 3x3 二值矩阵
    for combo in itertools.product([0, 1], repeat=9):
        mat = np.array(combo).reshape(3, 3)
        # 在 GF(2) 上，行列式为奇数（模 2 不为 0）即为可逆
        det = int(round(np.linalg.det(mat))) % 2
        if det != 0:
            blocks.append(mat)
    return blocks


def make_block_diag(blocks):
    """
    将一组 3x3 的矩阵组装成一个大的分块对角矩阵。
    """
    num_blocks = len(blocks)
    n = num_blocks * 3
    mat = np.zeros((n, n), dtype=int)
    for i, b in enumerate(blocks):
        mat[i * 3 : (i + 1) * 3, i * 3 : (i + 1) * 3] = b
    return mat


def generate_block_diag_candidates(num_blocks, max_samples=1000):
    """
    生成候选的分块对角矩阵集合 A_{BLT}。
    如果空间太大（例如 num_blocks > 2），则进行随机采样限制数量。
    """
    base_blocks = get_invertible_3x3_blocks()
    total_combos = len(base_blocks) ** num_blocks

    candidates = []
    # 始终确保包含单位阵作为初始化基准规则 A_1
    I_3 = np.eye(3, dtype=int)
    base_matrix = make_block_diag([I_3] * num_blocks)
    candidates.append(base_matrix)

    if total_combos <= max_samples:
        # 候选池较小，穷举所有组合
        for combo in itertools.product(base_blocks, repeat=num_blocks):
            mat = make_block_diag(combo)
            # 排除已加入的基准单位阵
            if not np.array_equal(mat, base_matrix):
                candidates.append(mat)
    else:
        # 候选池过大，随机采样以保证性能
        seen = {tuple(base_matrix.flatten())}
        while len(candidates) < max_samples:
            combo = [random.choice(base_blocks) for _ in range(num_blocks)]
            mat = make_block_diag(combo)
            flat_tup = tuple(mat.flatten())
            if flat_tup not in seen:
                seen.add(flat_tup)
                candidates.append(mat)

    return candidates


def matrix_hamming_distance(A, A_prime):
    """计算两个二值矩阵的 Hamming 距离 D_mat = popcount(A XOR A')"""
    return np.sum(A != A_prime)


def build_pattern_set(num_blocks, R):
    """
    基于最大最小准则构造多视角规则集合
    """
    # 1. 构造分块对角候选矩阵集合
    candidates = generate_block_diag_candidates(num_blocks)

    # 2. 初始化：取 A_1 = I 作为基准规则
    A_1 = candidates[0]
    selected_set = [A_1]
    remaining = candidates[1:]  # 剩下的全是非单位阵候选

    # 3. 按照最大最小准则迭代选取
    for r in range(1, R):
        if not remaining:
            break

        maximin_dist = -1
        best_idx = -1

        for idx, A in enumerate(remaining):
            # 计算当前候选矩阵到已选集合的最小距离
            min_dist = min(
                matrix_hamming_distance(A, A_prime) for A_prime in selected_set
            )

            # 选取使最小距离最大化的 A
            if min_dist > maximin_dist:
                maximin_dist = min_dist
                best_idx = idx

        best_A = remaining.pop(best_idx)
        selected_set.append(best_A)

    return selected_set


# ==========================================
# 测试与输出
# ==========================================
if __name__ == "__main__":
    # 参数设置：
    # K = 2 表示矩阵由 2 个 3x3 块构成，即整体为 6x6 矩阵
    # R = 4 表示需要提取出 4 条互补规则
    K = 16
    R = 4

    print(f"=== 开始构造分块对角规则集合 ===")
    print(f"包含的 3x3 对角块数量 K = {K} (总体维度 {K*3}x{K*3})")
    print(f"目标规则数 R = {R}\n")

    rule_set = build_pattern_set(K, R)

    for i, rule in enumerate(rule_set):
        print(f"规则 A_{i+1}:")
        print(rule)
        if i == 0:
            print("(初始化基准规则，单位阵)\n")
        else:
            dist = min(matrix_hamming_distance(rule, prev) for prev in rule_set[:i])
            print(f"(加入集合时与已有规则的最小 Hamming 距离 D_mat = {dist})\n")
