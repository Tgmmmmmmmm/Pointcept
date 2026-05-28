import os
import numpy as np
from plyfile import PlyData


def process_toronto3d(input_dir, output_dir):
    # 根据数据集图片和实验惯例，划分训练集和验证集
    splits = {"train": ["L001.ply", "L003.ply", "L004.ply"], "val": ["L002.ply"]}

    # 核心：必须扣除的坐标偏移，防止单精度 float 丢失特征细节
    UTM_OFFSET = np.array([627285, 4841948, 0], dtype=np.float64)

    for split_name, file_names in splits.items():
        split_dir = os.path.join(output_dir, split_name)
        os.makedirs(split_dir, exist_ok=True)

        for file_name in file_names:
            file_path = os.path.join(input_dir, file_name)
            if not os.path.exists(file_path):
                print(f"未找到文件 {file_path}，已跳过。")
                continue

            print(f"正在处理 {split_name} 划分中的 {file_name} ...")
            scene_name = file_name.replace(".ply", "")
            scene_dir = os.path.join(split_dir, scene_name)
            os.makedirs(scene_dir, exist_ok=True)

            # 读取 PLY 文件
            plydata = PlyData.read(file_path)
            v = plydata["vertex"].data

            # 1. 提取坐标并减去 UTM_OFFSET，保存为单精度浮点数
            x, y, z = v["x"], v["y"], v["z"]
            coord = np.vstack((x, y, z)).T.astype(np.float64) - UTM_OFFSET
            coord = coord.astype(np.float32)

            # 2. 提取 RGB 颜色属性
            r = v["red"] if "red" in v.dtype.names else v["r"]
            g = v["green"] if "green" in v.dtype.names else v["g"]
            b = v["blue"] if "blue" in v.dtype.names else v["b"]
            color = np.vstack((r, g, b)).T.astype(np.uint8)

            # 3. 提取特征属性 (如果需要将 intensity 送入网络)
            intensity_key = (
                "intensity" if "intensity" in v.dtype.names else "scalar_Intensity"
            )
            if intensity_key in v.dtype.names:
                intensity = np.array(v[intensity_key]).astype(np.float32).reshape(-1, 1)
                np.save(os.path.join(scene_dir, "intensity.npy"), intensity)

            # 4. 提取与映射标签
            label_key = "label" if "label" in v.dtype.names else "scalar_Label"
            labels = np.array(v[label_key]).astype(np.int32)

            segment = np.full_like(
                labels, fill_value=-1, dtype=np.int32
            )  # 默认初始化为 -1
            # 映射有效类，标签 1-8 转换为 0-7
            for original_id in range(1, 9):
                segment[labels == original_id] = original_id - 1

            # 保存为 Pointcept 标准格式
            np.save(os.path.join(scene_dir, "coord.npy"), coord)
            np.save(os.path.join(scene_dir, "color.npy"), color)
            np.save(os.path.join(scene_dir, "segment.npy"), segment)

            print(f"成功保存 {scene_name} 转换数据到 {scene_dir}")


# 执行预处理逻辑
process_toronto3d(
    input_dir="/media/tgm/TgM/dataset/toronto3d/toronto3d",
    output_dir="/media/tgm/TgM/dataset/toronto3d/processed",
)
