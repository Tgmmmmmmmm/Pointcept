"""
LitePT model

Author: Yuanwen Yue (yuayue@ethz.ch)
Please cite our work if the code is helpful to you.
"""

from functools import partial
from addict import Dict
import torch
import torch.nn as nn
import spconv.pytorch as spconv
import torch_scatter
from timm.layers import DropPath

try:
    import flash_attn
except ImportError:
    flash_attn = None

from pointcept.models.builder import MODELS
from pointcept.models.utils.misc import offset2bincount
from pointcept.models.utils.structure import Point
from pointcept.models.modules import PointModule, PointSequential

try:
    import pointrope as _kernels

    class PointROPE_func(torch.autograd.Function):

        @staticmethod
        def forward(ctx, tokens, positions, base, F0=1):
            ctx.save_for_backward(positions)
            ctx.saved_base = base
            ctx.saved_F0 = F0
            # tokens = tokens.clone() # uncomment this if inplace doesn't work
            _kernels.pointrope(tokens, positions, base, F0)
            ctx.mark_dirty(tokens)
            return tokens

        @staticmethod
        def backward(ctx, grad_res):
            positions, base, F0 = ctx.saved_tensors[0], ctx.saved_base, ctx.saved_F0
            _kernels.pointrope(grad_res, positions, base, -F0)
            ctx.mark_dirty(grad_res)
            return grad_res, None, None, None

    class PointROPE(torch.nn.Module):
        def __init__(self, freq=100.0, F0=1.0):
            super().__init__()
            self.base = freq
            self.F0 = F0

        def forward(self, tokens, positions):
            tokens = tokens.transpose(1, 2).contiguous()
            positions = positions.contiguous()
            tokens = PointROPE_func.apply(tokens, positions, self.base, self.F0)
            return tokens.transpose(1, 2).contiguous()

except Exception as e:
    print(
        f"[PointROPE] CUDA implementation unavailable ({type(e).__name__}: {e}). "
        "Using slower Pytorch fallback."
    )

    class PointROPE(torch.nn.Module):

        def __init__(self, freq=100.0, F0=1.0):
            super().__init__()
            self.base = freq
            self.F0 = F0
            self.cache = {}

        def get_cos_sin(self, D, seq_len, device, dtype):
            if (D, seq_len, device, dtype) not in self.cache:
                inv_freq = self.F0 / (
                    self.base ** (torch.arange(0, D, 2).float().to(device) / D)
                )
                t = torch.arange(seq_len, device=device, dtype=inv_freq.dtype)
                freqs = torch.einsum("i,j->ij", t, inv_freq).to(dtype)
                freqs = torch.cat((freqs, freqs), dim=-1)
                cos = freqs.cos()
                sin = freqs.sin()
                self.cache[D, seq_len, device, dtype] = (cos, sin)
            return self.cache[D, seq_len, device, dtype]

        @staticmethod
        def rotate_half(x):
            x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
            return torch.cat((-x2, x1), dim=-1)

        def apply_rope1d(self, tokens, pos1d, cos, sin):
            assert pos1d.ndim == 2
            cos = torch.nn.functional.embedding(pos1d, cos)[:, None, :, :]
            sin = torch.nn.functional.embedding(pos1d, sin)[:, None, :, :]
            return (tokens * cos) + (self.rotate_half(tokens) * sin)

        def forward(self, tokens, positions, max_seqlen=None):
            """
            input:
                * tokens: batch_size x nheads x ntokens x dim
                * positions: batch_size x ntokens x 3 (xyz position of each token)
            output:
                * tokens after appplying PointROPE (batch_size x nheads x ntokens x dim)
            """
            assert (
                tokens.size(3) % 3 == 0
            ), "number of dimensions should be a multiple of three"
            D = tokens.size(3) // 3
            assert positions.ndim == 3 and positions.shape[-1] == 3  # Batch, Seq, 3
            if max_seqlen == None:
                cos, sin = self.get_cos_sin(
                    D, int(positions.max()) + 1, tokens.device, tokens.dtype
                )
            else:  # use dynamic sequence length according to batched input
                cos, sin = self.get_cos_sin(
                    D, max_seqlen + 1, tokens.device, tokens.dtype
                )
            # split features into three parts along the feature dimension, and apply rope1d on each subspace
            x, y, z = tokens.chunk(3, dim=-1)
            x = self.apply_rope1d(x, positions[:, :, 0], cos, sin)
            y = self.apply_rope1d(y, positions[:, :, 1], cos, sin)
            z = self.apply_rope1d(z, positions[:, :, 2], cos, sin)
            tokens = torch.cat((x, y, z), dim=-1)
            return tokens


class STRING(nn.Module):
    def __init__(self, d, dc):
        super(STRING, self).__init__()
        self.d = d
        self.dc = dc

        # 论文建议学习正交矩阵 P 的基底 [cite: 147]
        # P = (I - S)(I + S)^-1，其中 S 是反对称矩阵 [cite: 141]
        self.S = nn.Parameter(torch.zeros(d, d))

        # 论文提到可以将频率设定为可学习参数 [cite: 87, 178]
        # 初始化可参考 RoPE 的衰减序列 [cite: 76]
        self.thetas = nn.ParameterList(
            [
                nn.Parameter(10000 ** (-2 * torch.arange(d // 2).float() / d))
                for _ in range(dc)
            ]
        )

    def get_orthogonal_P(self):
        """执行 Cayley 变换以获取正交矩阵 P [cite: 141]"""
        # 强制反对称性: A = S - S^T [cite: 171]
        A = self.S - self.S.transpose(0, 1)
        I = torch.eye(self.d, device=self.S.device)
        # P = (I - A)(I + A)^-1，使用线性求解器更高效 [cite: 144]
        return torch.linalg.solve(I + A, I - A)

    def forward(self, positions, tokens):
        """
        :param positions: (1, N, dc)
        :param tokens: (1, H, N, d_head)
        """
        # 1. 预处理维度
        B, H, N, d_head = tokens.shape
        pos = positions.squeeze(0)  # (N, dc)
        x = tokens.squeeze(0).transpose(0, 1)  # (N, H, d_h)

        # 2. 获取正交变换 P [cite: 139]
        P = self.get_orthogonal_P()[:d_head, :d_head]

        # 3. 变换基底：投影到 STRING 空间 [cite: 139]
        x = torch.matmul(x, P.transpose(0, 1))

        # 4. 执行多维旋转 (RoPE 核心逻辑) [cite: 78, 79]
        x_left, x_right = x[..., 0::2], x[..., 1::2]

        # 计算累加相位: phi = sum(pos_k * theta_k) [cite: 99]
        angles = 0
        for k in range(self.dc):
            # (N, 1) * (1, d_h//2) -> (N, d_h//2)
            angles += pos[:, k : k + 1] * self.thetas[k][: d_head // 2]

        cos, sin = angles.cos().unsqueeze(1), angles.sin().unsqueeze(
            1
        )  # (N, 1, d_h//2)

        # 复数旋转公式实现 [cite: 66]
        out_left = x_left * cos - x_right * sin
        out_right = x_left * sin + x_right * cos

        # 拼接回原始维度
        out = torch.stack([out_left, out_right], dim=-1).flatten(-2)

        # 5. 返回形状 (1, N, H, d_h) 适配后续 PointROPEAttention 的 squeeze 逻辑
        return out.unsqueeze(0)


class PointROPEAttention(PointModule):
    def __init__(
        self,
        channels,
        num_heads,
        patch_size,
        rope_freq,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        order_index=0,
        use_string_encoding=True,
    ):
        super().__init__()
        assert channels % num_heads == 0
        self.channels = channels
        self.num_heads = num_heads
        self.scale = qk_scale or (channels // num_heads) ** -0.5
        self.order_index = order_index

        self.patch_size = patch_size
        self.attn_drop = attn_drop

        self.qkv = torch.nn.Linear(channels, channels * 3, bias=qkv_bias)
        self.proj = torch.nn.Linear(channels, channels)
        self.proj_drop = torch.nn.Dropout(proj_drop)
        self.softmax = torch.nn.Softmax(dim=-1)

        # pointrope
        # 引入STRING编码
        self.use_string_encoding = use_string_encoding
        if self.use_string_encoding:
            self.string_encoding = STRING(d=channels, dc=3)
        else:
            self.rope = PointROPE(freq=rope_freq)

    @torch.no_grad()
    def get_padding_and_inverse(self, point):
        pad_key = "pad"
        unpad_key = "unpad"
        cu_seqlens_key = "cu_seqlens_key"
        if (
            pad_key not in point.keys()
            or unpad_key not in point.keys()
            or cu_seqlens_key not in point.keys()
        ):
            offset = point.offset
            bincount = offset2bincount(offset)
            bincount_pad = (
                torch.div(
                    bincount + self.patch_size - 1,
                    self.patch_size,
                    rounding_mode="trunc",
                )
                * self.patch_size
            )
            # only pad point when num of points larger than patch_size
            mask_pad = bincount > self.patch_size
            bincount_pad = ~mask_pad * bincount + mask_pad * bincount_pad
            _offset = nn.functional.pad(offset, (1, 0))
            _offset_pad = nn.functional.pad(torch.cumsum(bincount_pad, dim=0), (1, 0))
            pad = torch.arange(_offset_pad[-1], device=offset.device)
            unpad = torch.arange(_offset[-1], device=offset.device)
            cu_seqlens = []
            for i in range(len(offset)):
                unpad[_offset[i] : _offset[i + 1]] += _offset_pad[i] - _offset[i]
                if bincount[i] != bincount_pad[i]:
                    pad[
                        _offset_pad[i + 1]
                        - self.patch_size
                        + (bincount[i] % self.patch_size) : _offset_pad[i + 1]
                    ] = pad[
                        _offset_pad[i + 1]
                        - 2 * self.patch_size
                        + (bincount[i] % self.patch_size) : _offset_pad[i + 1]
                        - self.patch_size
                    ]
                pad[_offset_pad[i] : _offset_pad[i + 1]] -= _offset_pad[i] - _offset[i]
                cu_seqlens.append(
                    torch.arange(
                        _offset_pad[i],
                        _offset_pad[i + 1],
                        step=self.patch_size,
                        dtype=torch.int32,
                        device=offset.device,
                    )
                )
            point[pad_key] = pad
            point[unpad_key] = unpad
            point[cu_seqlens_key] = nn.functional.pad(
                torch.concat(cu_seqlens), (0, 1), value=_offset_pad[-1]
            )
        return point[pad_key], point[unpad_key], point[cu_seqlens_key]

    def forward(self, point):

        # 2. 基础参数设置
        H = self.num_heads  # 注意力头数
        K = self.patch_size  # 每个patch的点数
        C = self.channels  # 特征通道数
        C_per_head = C // H  # 每个头的通道数

        # 3. 获取填充映射和序列信息
        pad, unpad, cu_seqlens = self.get_padding_and_inverse(point)

        order = point.serialized_order[self.order_index][pad]
        inverse = unpad[point.serialized_inverse[self.order_index]]

        # 4.2 将特征通道均匀分成H组，每组负责学习一种空间排序模式
        # chunk操作返回H个张量的列表，每个形状为 [N, C_per_head]
        feat_groups = point.feat.chunk(H, dim=1)

        # 4.3 为每个特征组应用不同的排序方式
        feat_ordered_groups = []  # 存储排序后的特征组

        for group_idx, feat_group in enumerate(feat_groups):
            # 为当前特征组选择排序方式（循环使用可用排序）
            # 例如：group_idx=0用order_index=0, group_idx=1用order_index=1, 以此类推
            order_idx = (self.order_index + group_idx) % len(point.serialized_order)

            # 获取该排序方式对应的索引映射
            group_order = point.serialized_order[order_idx][pad]  # [N_padded]

            # 应用排序：将当前特征组按照选定的空间顺序重新排列
            # feat_group: [N, C_per_head] -> feat_ordered: [N_padded, C_per_head]
            feat_ordered = feat_group[group_order]

            feat_ordered_groups.append(feat_ordered)

        # 4.4 将所有排序后的特征组重新合并
        # 将H个 [N_padded, C_per_head] 张量合并为 [N_padded, C]
        feat_ordered_combined = torch.cat(feat_ordered_groups, dim=1)

        # padding and reshape feat and batch for serialized point patch
        qkv = self.qkv(feat_ordered_combined)  # [N_padded, 3*C]

        ## apply pointrope
        pos = point.grid_coord[order]  # [N, 3]
        pos = pos.reshape(-1, 3).unsqueeze(0)

        q, k, v = qkv.half().chunk(3, dim=-1)
        q = q.reshape(-1, H, C // H).transpose(0, 1)[None]  # [1, H, N, head_dim]
        k = k.reshape(-1, H, C // H).transpose(0, 1)[None]  # [1, H, N, head_dim]

        # 处理位置编码：根据`use_string_encoding`决定使用 RoPE 还是 STRING 编码
        if self.use_string_encoding:
            # 使用STRING位置编码
            pos = (
                point.grid_coord[order].reshape(-1, 3).unsqueeze(0).float()
            )  # [N, 3] 这里假设使用3D位置
            # 用STRING进行位置编码
            q_enc = self.string_encoding(pos, q.float()).to(q.dtype)
            k_enc = self.string_encoding(pos, k.float()).to(k.dtype)
            # 【关键修改】：因为 STRING 已经转置过了，这里直接 squeeze 即可得到 [N, H, d_h]
            q_final = q_enc.squeeze(0)
            k_final = k_enc.squeeze(0)
        else:
            # 使用PointROPE
            pos = point.grid_coord[order]  # [N, 3]
            pos = pos.reshape(-1, 3).unsqueeze(0)
            q_rope = self.rope(q.float(), pos).to(q.dtype)
            k_rope = self.rope(k.float(), pos).to(k.dtype)
            q_final = q_rope.squeeze(0).transpose(0, 1)
            k_final = k_rope.squeeze(0).transpose(0, 1)

        v_final = v.reshape(-1, H, C // H)
        # 计算注意力
        qkv_rotated = torch.stack([q_final, k_final, v_final], dim=1)

        feat = flash_attn.flash_attn_varlen_qkvpacked_func(
            qkv_rotated,
            cu_seqlens,
            max_seqlen=self.patch_size,
            dropout_p=self.attn_drop if self.training else 0,
            softmax_scale=self.scale,
        ).reshape(-1, C)

        feat = feat.to(qkv.dtype)
        # 注意：这里使用group_order对应的逆映射，因为feat是基于排序后特征计算的
        last_order_idx = (self.order_index + (H - 1)) % len(point.serialized_order)
        inverse = unpad[point.serialized_inverse[last_order_idx]]
        feat = feat[inverse]

        # ffn
        feat = self.proj(feat)
        feat = self.proj_drop(feat)
        point.feat = feat
        return point


class MLP(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels=None,
        out_channels=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()
        out_channels = out_channels or in_channels
        hidden_channels = hidden_channels or in_channels
        self.fc1 = nn.Linear(in_channels, hidden_channels)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_channels, out_channels)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Block(PointModule):
    def __init__(
        self,
        channels,
        num_heads,
        patch_size=48,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        act_layer=nn.GELU,
        pre_norm=True,
        order_index=0,
        cpe_indice_key=None,
        enable_conv=True,
        enable_attn=True,
        rope_freq=100.0,
    ):
        super().__init__()
        self.channels = channels
        self.pre_norm = pre_norm

        self.enable_conv = enable_conv
        self.enable_attn = enable_attn

        if self.enable_conv:
            self.conv = PointSequential(
                spconv.SubMConv3d(
                    channels,
                    channels,
                    kernel_size=3,
                    bias=True,
                    indice_key=cpe_indice_key,
                ),
                nn.Linear(channels, channels),
                norm_layer(channels),
            )
        else:
            self.norm0 = PointSequential(
                norm_layer(channels),
            )

        if self.enable_attn:
            self.norm1 = PointSequential(norm_layer(channels))
            self.attn = PointROPEAttention(
                channels=channels,
                patch_size=patch_size,
                rope_freq=rope_freq,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                attn_drop=attn_drop,
                proj_drop=proj_drop,
                order_index=order_index,
            )
            self.norm2 = PointSequential(norm_layer(channels))
            self.mlp = PointSequential(
                MLP(
                    in_channels=channels,
                    hidden_channels=int(channels * mlp_ratio),
                    out_channels=channels,
                    act_layer=act_layer,
                    drop=proj_drop,
                )
            )
            self.drop_path = PointSequential(
                DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
            )

    def forward(self, point: Point):
        if self.enable_conv:
            shortcut = point.feat
            point = self.conv(point)
            point.feat = shortcut + point.feat
        else:
            point = self.norm0(point)

        if self.enable_attn:
            shortcut = point.feat
            if self.pre_norm:
                point = self.norm1(point)
            point = self.drop_path(self.attn(point))
            point.feat = shortcut + point.feat
            if not self.pre_norm:
                point = self.norm1(point)

            shortcut = point.feat
            if self.pre_norm:
                point = self.norm2(point)
            point = self.drop_path(self.mlp(point))
            point.feat = shortcut + point.feat
            if not self.pre_norm:
                point = self.norm2(point)

        point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(point.feat)
        return point


class GridPooling(PointModule):
    def __init__(
        self,
        in_channels,
        out_channels,
        stride=2,
        norm_layer=None,
        act_layer=None,
        reduce="max",
        shuffle_orders=True,
        traceable=True,  # record parent and cluster
        re_serialization=False,
        serialization_order="z",
        rule_matrices=None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.stride = stride
        assert reduce in ["sum", "mean", "min", "max"]
        self.reduce = reduce
        self.shuffle_orders = shuffle_orders
        self.traceable = traceable

        self.proj = nn.Linear(in_channels, out_channels)
        if norm_layer is not None:
            self.norm = PointSequential(norm_layer(out_channels))
        if act_layer is not None:
            self.act = PointSequential(act_layer())

        self.re_serialization = re_serialization
        self.serialization_order = serialization_order
        self.rule_matrices = rule_matrices

    def forward(self, point: Point):
        if "grid_coord" in point.keys():
            grid_coord = point.grid_coord
        elif {"coord", "grid_size"}.issubset(point.keys()):
            grid_coord = torch.div(
                point.coord - point.coord.min(0)[0],
                point.grid_size,
                rounding_mode="trunc",
            ).int()
        else:
            raise AssertionError(
                "[gird_coord] or [coord, grid_size] should be include in the Point"
            )
        grid_coord = torch.div(grid_coord, self.stride, rounding_mode="trunc")
        grid_coord = grid_coord | point.batch.view(-1, 1) << 48
        grid_coord, cluster, counts = torch.unique(
            grid_coord,
            sorted=True,
            return_inverse=True,
            return_counts=True,
            dim=0,
        )
        grid_coord = grid_coord & ((1 << 48) - 1)
        # indices of point sorted by cluster, for torch_scatter.segment_csr
        _, indices = torch.sort(cluster)
        # index pointer for sorted point, for torch_scatter.segment_csr
        idx_ptr = torch.cat([counts.new_zeros(1), torch.cumsum(counts, dim=0)])
        # head_indices of each cluster, for reduce attr e.g. code, batch
        head_indices = indices[idx_ptr[:-1]]
        point_dict = Dict(
            feat=torch_scatter.segment_csr(
                self.proj(point.feat)[indices], idx_ptr, reduce=self.reduce
            ),
            coord=torch_scatter.segment_csr(
                point.coord[indices], idx_ptr, reduce="mean"
            ),
            grid_coord=grid_coord,
            batch=point.batch[head_indices],
        )
        if "origin_coord" in point.keys():
            point_dict["origin_coord"] = torch_scatter.segment_csr(
                point.origin_coord[indices], idx_ptr, reduce="mean"
            )
        if "condition" in point.keys():
            point_dict["condition"] = point.condition
        if "context" in point.keys():
            point_dict["context"] = point.context
        if "name" in point.keys():
            point_dict["name"] = point.name
        if "split" in point.keys():
            point_dict["split"] = point.split
        if "color" in point.keys():
            point_dict["color"] = torch_scatter.segment_csr(
                point.color[indices], idx_ptr, reduce="mean"
            )
        if "grid_size" in point.keys():
            point_dict["grid_size"] = point.grid_size * self.stride
        if "mask" in point.keys():
            point_dict["mask"] = (
                torch_scatter.segment_csr(
                    point.mask[indices].float(), idx_ptr, reduce="mean"
                )
                > 0.5
            )

        if self.traceable:
            point_dict["pooling_inverse"] = cluster
            point_dict["pooling_parent"] = point
        point = Point(point_dict)
        if self.norm is not None:
            point = self.norm(point)
        if self.act is not None:
            point = self.act(point)

        if self.re_serialization:
            point.serialization(
                order=self.serialization_order,
                shuffle_orders=self.shuffle_orders,
                rule_matrices=self.rule_matrices,
            )
        point.sparsify()
        return point


class GridUnpooling(PointModule):
    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels,
        norm_layer=None,
        act_layer=None,
        traceable=False,  # record parent and cluster
    ):
        super().__init__()
        self.proj = PointSequential(nn.Linear(in_channels, out_channels))
        self.proj_skip = PointSequential(nn.Linear(skip_channels, out_channels))

        if norm_layer is not None:
            self.proj.add(norm_layer(out_channels))
            self.proj_skip.add(norm_layer(out_channels))

        if act_layer is not None:
            self.proj.add(act_layer())
            self.proj_skip.add(act_layer())

        self.traceable = traceable

    def forward(self, point):
        assert "pooling_parent" in point.keys()
        assert "pooling_inverse" in point.keys()
        parent = point.pop("pooling_parent")
        inverse = point.pooling_inverse
        feat = point.feat

        parent = self.proj_skip(parent)
        parent.feat = parent.feat + self.proj(point).feat[inverse]
        parent.sparse_conv_feat = parent.sparse_conv_feat.replace_feature(parent.feat)

        if self.traceable:
            point.feat = feat
            parent["unpooling_parent"] = point
            parent["unpooling_inverse"] = inverse
        return parent


class Embedding(PointModule):
    def __init__(
        self,
        in_channels,
        embed_channels,
        norm_layer=None,
        act_layer=None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.embed_channels = embed_channels

        self.stem = PointSequential(
            conv=spconv.SubMConv3d(
                in_channels,
                embed_channels,
                kernel_size=5,
                padding=1,
                bias=False,
                indice_key="stem",
            )
        )
        if norm_layer is not None:
            self.stem.add(norm_layer(embed_channels), name="norm")
        if act_layer is not None:
            self.stem.add(act_layer(), name="act")

    def forward(self, point: Point):
        point = self.stem(point)
        return point


@MODELS.register_module("LitePT-v1")
class LitePT(PointModule):
    def __init__(
        self,
        in_channels=6,
        order=("z", "z-trans"),
        rule_matrices=None,  # 接收矩阵列表
        stride=(2, 2, 2, 2),
        enc_depths=(2, 2, 2, 6, 2),
        enc_channels=(36, 72, 144, 252, 504),
        enc_num_head=(2, 4, 8, 14, 28),
        enc_patch_size=(1024, 1024, 1024, 1024, 1024),
        enc_conv=(True, True, True, False, False),
        enc_attn=(False, False, False, True, True),
        enc_rope_freq=(100.0, 100.0, 100.0, 100.0, 100.0),
        dec_depths=(0, 0, 0, 0),
        dec_channels=(72, 72, 144, 252),
        dec_num_head=(4, 4, 8, 14),
        dec_patch_size=(1024, 1024, 1024, 1024),
        dec_conv=(False, False, False, False),
        dec_attn=(False, False, False, False),
        dec_rope_freq=(100.0, 100.0, 100.0, 100.0),
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.3,
        pre_norm=True,
        shuffle_orders=True,
        enc_mode=False,
    ):
        super().__init__()
        self.num_stages = len(enc_depths)
        self.order = [order] if isinstance(order, str) else order
        self.enc_mode = enc_mode
        self.shuffle_orders = shuffle_orders

        self.enc_conv = enc_conv
        self.enc_attn = enc_attn
        self.dec_conv = dec_conv
        self.dec_attn = dec_attn

        assert self.num_stages == len(stride) + 1
        assert self.num_stages == len(enc_depths)
        assert self.num_stages == len(enc_channels)
        assert self.num_stages == len(enc_num_head)
        assert self.num_stages == len(enc_patch_size)
        assert self.enc_mode or self.num_stages == len(dec_depths) + 1
        assert self.enc_mode or self.num_stages == len(dec_channels) + 1
        assert self.enc_mode or self.num_stages == len(dec_num_head) + 1
        assert self.enc_mode or self.num_stages == len(dec_patch_size) + 1

        # 1. 规范化并解析矩阵配置 (自动判断是几条曲线)
        self.rule_matrices = self._parse_rule_matrices(rule_matrices)
        num_diy_rules = len(self.rule_matrices) if self.rule_matrices else 0

        # 2. 核心逻辑：自动展开 order 列表
        raw_order = [order] if isinstance(order, str) else list(order)
        self.order = []

        for o in raw_order:
            if o == "diy":
                assert num_diy_rules > 0, "使用 diy order 但没有传入 rule_matrices!"
                # 传入了几个规则，就裂变出几条曲线
                for i in range(num_diy_rules):
                    self.order.append(f"diy_{i}")

            elif o == "diy-trans":
                assert (
                    num_diy_rules > 0
                ), "使用 diy-trans order 但没有传入 rule_matrices!"
                for i in range(num_diy_rules):
                    self.order.append(f"diy_{i}-trans")

            else:
                self.order.append(o)

        # norm layers
        bn_layer = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)
        ln_layer = nn.LayerNorm

        # activation layers
        act_layer = nn.GELU

        self.embedding = Embedding(
            in_channels=in_channels,
            embed_channels=enc_channels[0],
            norm_layer=bn_layer,
            act_layer=act_layer,
        )

        # encoder
        enc_drop_path = [
            x.item() for x in torch.linspace(0, drop_path, sum(enc_depths))
        ]
        self.enc = PointSequential()
        for s in range(self.num_stages):
            enc_drop_path_ = enc_drop_path[
                sum(enc_depths[:s]) : sum(enc_depths[: s + 1])
            ]
            enc = PointSequential()
            if s > 0:
                enc.add(
                    GridPooling(
                        in_channels=enc_channels[s - 1],
                        out_channels=enc_channels[s],
                        stride=stride[s - 1],
                        norm_layer=bn_layer,
                        act_layer=act_layer,
                        re_serialization=enc_attn[s],
                        serialization_order=self.order,
                        rule_matrices=self.rule_matrices,
                    ),
                    name="down",
                )
            for i in range(enc_depths[s]):
                enc.add(
                    Block(
                        channels=enc_channels[s],
                        num_heads=enc_num_head[s],
                        patch_size=enc_patch_size[s],
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias,
                        qk_scale=qk_scale,
                        attn_drop=attn_drop,
                        proj_drop=proj_drop,
                        drop_path=enc_drop_path_[i],
                        norm_layer=ln_layer,
                        act_layer=act_layer,
                        pre_norm=pre_norm,
                        order_index=i % len(self.order),
                        cpe_indice_key=f"stage{s}",
                        enable_conv=enc_conv[s],
                        enable_attn=enc_attn[s],
                        rope_freq=enc_rope_freq[s],
                    ),
                    name=f"block{i}",
                )
            if len(enc) != 0:
                self.enc.add(module=enc, name=f"enc{s}")

        # decoder
        if not self.enc_mode:
            dec_drop_path = [
                x.item() for x in torch.linspace(0, drop_path, sum(dec_depths))
            ]
            self.dec = PointSequential()
            dec_channels = list(dec_channels) + [enc_channels[-1]]
            for s in reversed(range(self.num_stages - 1)):
                dec_drop_path_ = dec_drop_path[
                    sum(dec_depths[:s]) : sum(dec_depths[: s + 1])
                ]
                dec_drop_path_.reverse()
                dec = PointSequential()
                dec.add(
                    GridUnpooling(
                        in_channels=dec_channels[s + 1],
                        skip_channels=enc_channels[s],
                        out_channels=dec_channels[s],
                        norm_layer=bn_layer,
                        act_layer=act_layer,
                    ),
                    name="up",
                )
                for i in range(dec_depths[s]):
                    dec.add(
                        Block(
                            channels=dec_channels[s],
                            num_heads=dec_num_head[s],
                            patch_size=dec_patch_size[s],
                            mlp_ratio=mlp_ratio,
                            qkv_bias=qkv_bias,
                            qk_scale=qk_scale,
                            attn_drop=attn_drop,
                            proj_drop=proj_drop,
                            drop_path=dec_drop_path_[i],
                            norm_layer=ln_layer,
                            act_layer=act_layer,
                            pre_norm=pre_norm,
                            order_index=i % len(self.order),
                            cpe_indice_key=f"stage{s}",
                            enable_conv=dec_conv[s],
                            enable_attn=dec_attn[s],
                            rope_freq=dec_rope_freq[s],
                        ),
                        name=f"block{i}",
                    )
                self.dec.add(module=dec, name=f"dec{s}")

    def _parse_rule_matrices(self, rule_matrices):
        """
        极其鲁棒的矩阵解析器，支持多种直觉写法：
        写法0: M1 -> 只有一条曲线，使用1个矩阵 (传入单矩阵)
        写法1: [M1, M2] -> 解析为 2 条独立的曲线，每条使用 1 个矩阵
        写法2: [[M1, M2], [M3]] -> 解析为 2 条曲线，第一条交替使用 M1/M2，第二条使用 M3
        """
        if rule_matrices is None:
            return []

        def to_tensor(m):
            return (
                torch.tensor(m, dtype=torch.int32)
                if not isinstance(m, torch.Tensor)
                else m.to(torch.int32)
            )

        def is_2d_matrix(obj):
            """探测器：判断一个对象是否是单一的 2D 矩阵 (支持 Tensor 或嵌套 List)"""
            if isinstance(obj, torch.Tensor):
                return obj.ndim == 2
            if isinstance(obj, (list, tuple)):
                if len(obj) == 0:
                    return False
                # 检查第一行是否还是列表
                if not isinstance(obj[0], (list, tuple)):
                    return False
                # [核心逻辑]：检查第一行的第一个元素，如果是纯数字，说明到尽头了，这是个2D矩阵
                if not isinstance(obj[0][0], (int, float)):
                    return False
                return True
            return False

        # 情况 0: 整个 rule_matrices 就是一个单独的 2D 矩阵
        if is_2d_matrix(rule_matrices):
            return [[to_tensor(rule_matrices)]]

        parsed = []
        if isinstance(rule_matrices, (list, tuple)):
            for item in rule_matrices:
                if is_2d_matrix(item):
                    # 情况 1: item 本身是一个 2D 矩阵 -> 视为一条独立曲线
                    parsed.append([to_tensor(item)])
                elif isinstance(item, (list, tuple)) or (
                    isinstance(item, torch.Tensor) and item.ndim == 3
                ):
                    # 情况 2: item 是一个列表，里面装了多个矩阵 -> 视为一条交替使用矩阵的曲线
                    parsed.append([to_tensor(m) for m in item])
                else:
                    raise ValueError(f"无法解析矩阵配置，结构不合法: {item}")
            return parsed

        return []

    def forward(self, data_dict):
        point = Point(data_dict)
        if self.enc_attn[0]:

            point.serialization(
                order=self.order,
                shuffle_orders=self.shuffle_orders,
                rule_matrices=self.rule_matrices,
            )
        point.sparsify()

        point = self.embedding(point)
        point = self.enc(point)

        if not self.enc_mode:
            point = self.dec(point)

        return point
