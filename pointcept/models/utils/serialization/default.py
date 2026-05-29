import torch
from .z_order import xyz2key as z_order_encode_
from .z_order import key2xyz as z_order_decode_
from .hilbert import encode as hilbert_encode_
from .hilbert import decode as hilbert_decode_
from .diy_order import matrix2key as diy_order_encode_


@torch.inference_mode()
def encode(grid_coord, batch=None, depth=16, order="z", rule_matrices=None):

    if order == "z":
        code = z_order_encode(grid_coord, depth=depth)
    elif order == "z-trans":
        code = z_order_encode(grid_coord[:, [1, 0, 2]], depth=depth)
    elif order == "hilbert":
        code = hilbert_encode(grid_coord, depth=depth)
    elif order == "hilbert-trans":
        code = hilbert_encode(grid_coord[:, [1, 0, 2]], depth=depth)
    elif order.startswith("diy"):
        # 1. 解析后缀与变体
        is_trans = "-trans" in order
        clean_order = order.replace("-trans", "")
        # 从 "diy_0", "diy_1" 中提取出 0, 1
        matrix_idx = int(clean_order.split("_")[1]) if "_" in clean_order else 0

        # 2. 精准拿到属于当前曲线的规则
        # 因为第一步已经将其标准化为列表的列表，这里直接用 idx 提取
        current_rule = rule_matrices[matrix_idx]

        # 3. 交换坐标并执行底层的矩阵编码
        coords = grid_coord[:, [1, 0, 2]] if is_trans else grid_coord
        code = diy_order_encode(coords, current_rule, depth=depth)
    else:
        raise NotImplementedError(f"Unsupported order: {order}")
    if batch is not None:
        batch = batch.long()
        code = batch << depth * 3 | code
    return code


@torch.inference_mode()
def decode(code, depth=16, order="z"):
    assert order in {"z", "hilbert"}
    batch = code >> depth * 3
    code = code & ((1 << depth * 3) - 1)
    if order == "z":
        grid_coord = z_order_decode(code, depth=depth)
    elif order == "hilbert":
        grid_coord = hilbert_decode(code, depth=depth)
    else:
        raise NotImplementedError
    return grid_coord, batch


def z_order_encode(grid_coord: torch.Tensor, depth: int = 16):
    x, y, z = grid_coord[:, 0].long(), grid_coord[:, 1].long(), grid_coord[:, 2].long()
    # we block the support to batch, maintain batched code in Point class
    code = z_order_encode_(x, y, z, b=None, depth=depth)
    return code


def z_order_decode(code: torch.Tensor, depth):
    x, y, z, _ = z_order_decode_(code, depth=depth)
    grid_coord = torch.stack([x, y, z], dim=-1)  # (N,  3)
    return grid_coord


def hilbert_encode(grid_coord: torch.Tensor, depth: int = 16):
    return hilbert_encode_(grid_coord, num_dims=3, num_bits=depth)


def hilbert_decode(code: torch.Tensor, depth: int = 16):
    return hilbert_decode_(code, num_dims=3, num_bits=depth)


def diy_order_encode(grid_coord: torch.Tensor, rule_matrices: list, depth: int = 16):
    # 强制每层深度为1，防越界且兼容 Pooling
    level_list = [1] * depth
    # 循环展开该规则内的矩阵以填满 16 层 depth
    submatrices = [rule_matrices[i % len(rule_matrices)] for i in range(depth)]

    return diy_order_encode_(
        coords=grid_coord,
        dim=3,
        depth=depth,
        level_list=level_list,
        submatrices=submatrices,
    )
