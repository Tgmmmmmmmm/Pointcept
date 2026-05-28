import os
import numpy as np
from pointcept.utils.cache import shared_dict
from .builder import DATASETS
from .defaults import DefaultDataset


@DATASETS.register_module()
class Toronto3DDataset(DefaultDataset):
    # 明确规定 Toronto-3D 支持加载的合法资源文件
    # Toronto-3D 包含 XYZ, RGB, Intensity 等属性
    VALID_ASSETS = [
        "coord",  # 对应 XYZ
        "color",  # 对应 RGB
        "intensity",  # 对应 反射强度
        "segment",  # 对应 8 个类别的标签
    ]

    def __init__(self, **kwargs):
        # Toronto-3D 通常不需要类似 ScanNet 的 label-efficient 文件(lr_file/la_file)
        # 直接透传参数给基类 DefaultDataset 即可
        super().__init__(**kwargs)

    def get_data(self, idx):
        # 1. 获取当前数据切块的路径和名称
        data_path = self.data_list[idx % len(self.data_list)]
        name = self.get_data_name(idx)
        split = self.get_split_name(idx)

        # 2. 检查缓存 (Pointcept 提升训练速度的核心机制)
        if self.cache:
            cache_name = f"pointcept-{name}"
            return shared_dict(cache_name)

        # 3. 动态加载磁盘上的 .npy 文件
        data_dict = {}
        assets = os.listdir(data_path)
        for asset in assets:
            if not asset.endswith(".npy"):
                continue
            if asset[:-4] not in self.VALID_ASSETS:
                continue
            data_dict[asset[:-4]] = np.load(os.path.join(data_path, asset))

        # 4. 补充基础元信息
        data_dict["name"] = name
        data_dict["split"] = split

        # 5. 强制类型转换 (非常重要，防止 PyTorch Tensor 类型错误)
        data_dict["coord"] = data_dict["coord"].astype(np.float32)
        data_dict["color"] = data_dict["color"].astype(np.float32)

        # 处理特有属性：Intensity
        if "intensity" in data_dict.keys():
            data_dict["intensity"] = data_dict["intensity"].astype(np.float32)
            # 如果预处理时 intensity 是一维的，这里需扩展为二维 (N, 1) 方便后续 concat
            if len(data_dict["intensity"].shape) == 1:
                data_dict["intensity"] = data_dict["intensity"].reshape(-1, 1)
        else:
            # 鲁棒性：如果某些区域没有提供 intensity，默认填 0
            data_dict["intensity"] = np.zeros(
                (data_dict["coord"].shape[0], 1), dtype=np.float32
            )

        # 6. 处理标签 (segment)
        if "segment" in data_dict.keys():
            data_dict["segment"] = data_dict["segment"].reshape([-1]).astype(np.int32)
        else:
            # 鲁棒性：如果是测试集且没有标签，全部赋予 ignore_index (-1)
            data_dict["segment"] = (
                np.ones(data_dict["coord"].shape[0], dtype=np.int32) * self.ignore_index
            )

        return data_dict
