# ST-AWF

本仓库为论文 **Spatial-temporal Attributes Enhanced Prompt Weighting and Fusion for Video Recognition (ST-AWF)** 的官方实现，主要参考并基于 [ViFi-CLIP](https://github.com/muzairkhattak/ViFi-CLIP)。

## 功能概览
- 时空属性增强的提示权重与融合机制（ATPROMPT）
- 支持 zero-shot / few-shot / base-to-novel 设置
- 通过 YAML 配置管理训练与评测

## 环境依赖
- torch==1.11.0
- torchvision==0.12.0
- mmcv-full
- decord
- ftfy
- einops
- timm
- regex
- yacs
- pandas

安装依赖：
```bash
pip install -r requirements.txt
```
版本以 `requirements.txt` 为准，若需使用更新版本请自行验证兼容性。

## 数据准备
在对应配置文件中设置以下字段：
- `DATA.ROOT`：数据根目录
- `DATA.TRAIN_FILE` / `DATA.VAL_FILE`：训练/验证列表文件
- `DATA.LABEL_LIST`：类别名称列表（见 `labels/`）

标注文件格式（txt，空格分隔）示例：
```text
videos/sample.mp4 0
```
其中 0 为类别索引。
划分文件位于 `datasets_splits/`，已包含 Kinetics-400/600、UCF101、HMDB51、Something-Something V2 的常用划分与标签示例。

## 训练 / 评测
单机多卡示例（将 8 替换为实际 GPU 数量）：
```bash
torchrun --nproc_per_node=8 \
  main.py --config configs/zero_shot/train/k400/16_16_vifi_clip.yaml \
  --output exp/k400
```

仅测试（zero-shot / base-to-novel / few-shot 均适用）：
```bash
torchrun --nproc_per_node=8 \
  main.py --config configs/zero_shot/eval/ucf/16_32_vifi_clip_zs_ucf101_split1.yaml \
  --only_test --output exp/ucf_zs
```

常用参数：
- `--pretrained PATH`：加载预训练权重
- `--resume PATH`：断点续训
- `--opts KEY VALUE`：覆盖配置项

## 配置说明
配置文件位于 `configs/`，按任务划分：
- `zero_shot/`：零样本训练与评测
- `few_shot/`：小样本设置
- `base2novel/`：基类到新类迁移评测

## 致谢
本项目基于 [ViFi-CLIP](https://github.com/muzairkhattak/ViFi-CLIP) 实现并进行了扩展，感谢其开源贡献。
