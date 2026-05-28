_base_ = ["../_base_/default_runtime.py"]

# ==============================================================================
# 1. 基础数据集元信息定义
# ==============================================================================
dataset_type = "Toronto3DDataset"
data_root = "data/toronto3d"
ignore_index = -1
num_classes = 8
names = [
    "Road",
    "Road marking",
    "Natural",
    "Building",
    "Utility line",
    "Pole",
    "Car",
    "Fence",
]

# ==============================================================================
# 2. 模型架构配置
# ==============================================================================
model = dict(
    type="DefaultSegmentorV2",
    num_classes=8,
    backbone_out_channels=64,
    backbone=dict(
        type="PT-v3m1",
        in_channels=6,  # 纯 RGB 为 3
        order=["z", "z-trans", "hilbert", "hilbert-trans"],
        stride=[2, 2, 2, 2],
        enc_depths=[2, 2, 2, 6, 2],
        enc_channels=[32, 64, 128, 256, 512],
        enc_num_head=[2, 4, 8, 16, 32],
        dec_depths=[2, 2, 2, 2],
        dec_channels=[64, 64, 128, 256],
        dec_num_head=[4, 4, 8, 16],
        # 源码中新增或依赖默认值的序列化块大小参数（可省略，默认全为 48）
        # enc_patch_size=[48, 48, 48, 48, 48],
        # dec_patch_size=[48, 48, 48, 48],
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.3,
        pre_norm=True,
        shuffle_orders=True,
        enable_rpe=False,
        enable_flash=True,
        upcast_attention=False,
        upcast_softmax=False,
        enc_mode=False,
        # 下面这三行是被彻底删除的，千万不要再加回来：
        # kv_channels=16,          # 源码已弃用
        # qva_activation="Identity", # 源码已弃用
        # cls_mode=False,          # 源码已弃用
    ),
    criteria=[
        dict(type="CrossEntropyLoss", loss_weight=1.0, ignore_index=ignore_index),
        dict(
            type="LovaszLoss",
            mode="multiclass",
            loss_weight=1.0,
            ignore_index=ignore_index,
        ),
    ],
)
# ==============================================================================
# 3. 数据管道与增强配置 (严格适配 PT-v3m1 的最新 API)
# ==============================================================================
train_transform = [
    dict(type="CenterShift", apply_z=True),
    # 空间数据增强
    dict(type="RandomScale", scale=[0.9, 1.1]),
    dict(type="RandomFlip", p=0.5),
    dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.5),
    # 网格采样 (删除 keys，加入 return_grid_coord)
    dict(
        type="GridSample",
        grid_size=0.06,
        hash_type="fnv",
        mode="train",
        return_grid_coord=True,
    ),
    # 球面裁剪控制最大点数防 OOM (需放在 GridSample 之后)
    dict(type="SphereCrop", point_max=80000, mode="random"),
    dict(type="CenterShift", apply_z=False),
    dict(type="ToTensor"),
    # 组装网络输入 (必须向 keys 中注入 grid_coord)
    dict(
        type="Collect",
        keys=("coord", "grid_coord", "segment"),
        feat_keys=("color", "coord"),
    ),
]

val_transform = [
    dict(type="CenterShift", apply_z=True),
    # 【核心修复】：为验证集也加上裁剪限制，最多允许 20 万个点进入 12GB GPU
    dict(type="SphereCrop", point_max=200000, mode="random"),
    dict(type="Copy", keys_dict={"segment": "origin_segment"}),
    dict(
        type="GridSample",
        grid_size=0.06,
        hash_type="fnv",
        mode="train",
        return_grid_coord=True,
        return_inverse=True,
    ),
    dict(type="CenterShift", apply_z=False),
    dict(type="ToTensor"),
    dict(
        type="Collect",
        keys=("coord", "grid_coord", "segment", "origin_segment", "inverse"),
        feat_keys=("color", "coord"),
    ),
]

data = dict(
    num_classes=num_classes,
    ignore_index=ignore_index,
    names=names,
    train=dict(
        type=dataset_type,
        split="train",
        data_root=data_root,
        transform=train_transform,
        # cache=True,  # 开启内存缓存
    ),
    val=dict(
        type=dataset_type,
        split="val",
        data_root=data_root,
        transform=val_transform,
        # cache=True,
    ),
    test=dict(
        type=dataset_type,
        split="val",  # 用 L002 进行测试
        data_root=data_root,
        transform=[
            dict(type="CenterShift", apply_z=True),
        ],
        test_mode=True,  # 告诉 Dataset 开启碎片化切块模式
        test_cfg=dict(
            voxelize=dict(
                type="GridSample",
                grid_size=0.06,
                hash_type="fnv",
                mode="test",
                return_grid_coord=True,
            ),
            crop=None,
            post_transform=[
                dict(type="CenterShift", apply_z=False),
                dict(type="ToTensor"),
                dict(
                    type="Collect",
                    keys=("coord", "grid_coord", "index"),
                    feat_keys=("color", "coord"),  # 严格对齐训练时的输入通道 (3+3=6维)
                ),
            ],
            # TTA (Test-Time Augmentation) 测试期增强。这里填入一个缩放比例 1:1 的矩阵，表示原图测试
            aug_transform=[
                [dict(type="RandomScale", scale=[1, 1])],
            ],
        ),
    ),
)

# ==============================================================================
# 4. 优化器与训练调度
# ==============================================================================
optimizer = dict(type="AdamW", lr=0.006, weight_decay=0.05)
scheduler = dict(
    type="OneCycleLR",
    max_lr=0.006,
    pct_start=0.05,
    anneal_strategy="cos",
    div_factor=10.0,
    final_div_factor=10.0,
)

weight_decay = 0.05
epoch = 150
eval_epoch = 10

batch_size = 1  # 单卡的 Batch Size (可根据你的显存大小微调，如 24G 显存可设 8 甚至 12)
num_worker = 8
