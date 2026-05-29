import numpy as np
import itertools
import random


def get_invertible_3x3_blocks():
    """
    生成所有在 GF(2) 上可逆的 3x3 二值矩阵（共 168 个）。
    """
    blocks = []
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


def generate_block_diag_candidates(
    num_blocks, identical_blocks=False, max_samples=1000
):
    """
    生成候选的分块对角矩阵集合 A_{BLT}。
    :param num_blocks: 对角线上 3x3 块的数量 (K)
    :param identical_blocks: 是否要求所有的对角块必须完全相同
    """
    base_blocks = get_invertible_3x3_blocks()
    candidates = []

    # 始终确保包含单位阵作为初始化基准规则 A_1
    I_3 = np.eye(3, dtype=int)
    base_matrix = make_block_diag([I_3] * num_blocks)
    candidates.append(base_matrix)

    if identical_blocks:
        # 【情况 1】要求所有块相同：候选空间固定为 168 种，直接全量生成
        for block in base_blocks:
            if not np.array_equal(block, I_3):
                # 将同一个块复制 num_blocks 次
                mat = make_block_diag([block] * num_blocks)
                candidates.append(mat)
    else:
        # 【情况 2】块可以不同：按之前的逻辑穷举或采样
        total_combos = len(base_blocks) ** num_blocks
        if total_combos <= max_samples:
            for combo in itertools.product(base_blocks, repeat=num_blocks):
                mat = make_block_diag(combo)
                if not np.array_equal(mat, base_matrix):
                    candidates.append(mat)
        else:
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
    """计算 Hamming 距离 D_mat = popcount(A XOR A')"""
    return np.sum(A != A_prime)


def build_pattern_set(num_blocks, R, identical_blocks=False):
    """
    基于最大最小准则构造多视角规则集合
    """
    candidates = generate_block_diag_candidates(num_blocks, identical_blocks)

    A_1 = candidates[0]
    selected_set = [A_1]
    remaining = candidates[1:]

    for r in range(1, R):
        if not remaining:
            print("警告：候选池已耗尽，无法选出更多独特规则。")
            break

        maximin_dist = -1
        best_idx = -1

        for idx, A in enumerate(remaining):
            min_dist = min(
                matrix_hamming_distance(A, A_prime) for A_prime in selected_set
            )
            if min_dist > maximin_dist:
                maximin_dist = min_dist
                best_idx = idx

        best_A = remaining.pop(best_idx)
        selected_set.append(best_A)

    return selected_set


# ==========================================
# 测试与输出打印
# ==========================================
if __name__ == "__main__":
    K = 16  # 3 个 3x3 块，构成 9x9 矩阵
    R = 4  # 提取 4 条规则
    IDENTICAL = True  # 开启“对角块全相同”约束

    print(f"=== 开始构造分块对角规则集合 ===")
    print(f"参数: K = {K} (维度 {K*3}x{K*3}), R = {R}, 对角块全相同 = {IDENTICAL}\n")

    rule_set = build_pattern_set(K, R, identical_blocks=IDENTICAL)

    for i, rule in enumerate(rule_set):
        print(f"规则 A_{i+1}:")
        print(rule)
        if i == 0:
            print("(初始化基准规则，单位阵)\n")
        else:
            dist = min(matrix_hamming_distance(rule, prev) for prev in rule_set[:i])
            print(f"(加入集合时与已有规则的最小 Hamming 距离 D_mat = {dist})\n")
