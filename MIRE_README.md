# MIRE 电商多模态分类 — 项目文档

> 基于 MIRE 竞赛思路（多模态大模型生成式分类）完成电商场景分类
> 赛题：[Multi-modal Intent Recognition in E-commerce Scenarios](https://github.com/liujunwen23/MIRE)

---

## 一、任务概述

48 类电商场景分类，包含两个子任务：

| 任务 | 说明 | 示例 |
|:-----|:-----|:-----|
| 🖼️ 图像场景分类 | 用户发图到客服，判断图片属于什么电商场景 | 商品头图、订单详情页、支付页面... |
| 💬 对话意图分类 | 根据用户与客服的多轮对话判断意图 | 询问库存、售后维权、退款... |

**难点：**
- 严重类别不平衡（头部 1550 条 vs 尾部 3 条）
- 部分样本仅有图片（instruction 是模板文本，BERT 几乎无有效输入）
- 图片中大量文字（按钮、价格、标题）未被利用

---

## 二、两条技术路线

### 路线 A：BERT + InternViT-6B 融合分类

```
文本 ──→ BERT(chinese-macbert-base, 110M)
              │
              ├── [CLS] ──→ Linear(768→512) ────→ ┐
              │                                    ├── Concat ──→ MLP ──→ 48类
图片 ──→ InternViT-6B (冻结) ──→ pooler(3200)     ┘
              │                    │
              └── Linear(3200→512) ┘
              
OCR 文本 ──→ 拼接到 instruction → BERT 一起处理
```

| 组件 | 参数 | 是否训练 |
|:-----|:----:|:-------:|
| BERT 文本编码器 | 110M | ✅ 全量微调 |
| InternViT-6B 图像编码器 | 6B | ❌ 冻结 |
| 文本投影层 | 512维 | ✅ |
| 图像投影层 | 512维 | ✅ |
| 门控融合 + MLP 分类头 | ~3M | ✅ |
| **可训练参数合计** | **~600M** | |

#### 关键设计

1. **OCR 增强** — 用 EasyOCR 提取图片中的文字，拼接到文本输入
2. **Focal Loss** (γ=2.0, α=0.25) — 解决类别不平衡
3. **类别加权采样** — WeightedRandomSampler 按类别频率采样
4. **门控融合** — 可学习的门控权重动态调节图文占比
5. **BN 冻结** — `train()` 重写确保冻结编码器 BN 层保持 eval 状态
6. **精简保存** — 只保存可训练参数（~200MB vs 全量 11.4GB）

#### 训练参数

| 参数 | 值 |
|:-----|:---:|
| Batch size | 8 |
| Learning rate | 2e-5 (文本), 2e-4 (分类头) |
| 调度器 | warmup(10%) + CosineAnnealingWarmRestarts |
| 早停 | 7 epoch 无提升 |
| Epochs | 20 |
| 图像尺寸 | 448×448 |
| 文本长度 | 512 |

---

### 路线 B：InternVL2.5-2B LoRA 生成式分类

```
图片 ──→ DynamicPreprocess ──→ 448×448 tiles
                                      │
OCR 文本 ──────────────────────────→ 拼接 Prompt
                                      │
instruction ───────────────────────→ <image>\n{ocr_text}\n{instruction}\n类别：
                                      │
                                      ↓
                          InternVL2.5-2B (ViT 300M + InternLM2-1.8B)
                                      │
                                  LoRA (r=16)
                                      │
                                      ↓
                              生成分类标签（生成式）
```

| 组件 | 参数 | 是否训练 |
|:-----|:----:|:-------:|
| ViT 视觉编码器 | 300M | ❌ 冻结 |
| MLP 连接器 | ~10M | ❌ 冻结 |
| LLM (InternLM2-1.8B) | 1.8B | ✅ LoRA |
| LoRA 可训练 | 15.7M | ✅ |
| **训练方式** | | Deepspeed ZeRO-1 |

#### LoRA 配置

- 只对 LLM 做 LoRA（冻结 ViT 和 MLP）
- r=16, target: attention q/k/v/o + FFN w1/w2/w3
- 4bit/bf16 混合精度
- Dynamic image size (max 4 tiles + thumbnail)

---

## 三、数据流

```
all.json (17442 条)
  │
  ├── 80% 训练 ──→ train_loader (WeightedRandomSampler)
  ├── 10% 验证 ──→ val_loader
  └── 10% 测试 ──→ test_loader
       │
       ├── 图片: dataset_images/xxx.jpg (全部存在，无缺失)
       │
       └── OCR: ocr_cache.json (EasyOCR, 缩放0.5倍加速)
             ├── 图内中文/英文文本提取
             └── 以 [图片文字] 前缀拼接到 instruction
```

**数据统计：**
- 总样本：17,442
- 单图样本：16,604 (95.2%)
- 多图样本：838 (4.8%) — 仅使用第一张图
- 类别数：48
- OCR 覆盖率：→ 后台完成中（4000/17442 → 17442）

---

## 四、文件清单

### 核心文件

| 文件 | 说明 |
|:-----|:------|
| `config_multimodal_v2.py` | 配置文件（路径、参数、类别列表） |
| `data_multimodal_v2.py` | 多模态数据加载器（含OCR增强） |
| `model_multimodal_v2.py` | BERT+InternViT-6B 融合模型 |
| `train_multimodal_v2.py` | 训练脚本（Focal Loss, warmup, 早停） |
| `preprocess_ocr.py` | OCR 预处理（GPU加速，断点续传） |

### MIRE 竞赛工具

| 文件 | 说明 |
|:-----|:------|
| `cal_acc.py` | 评估：F1加权/Acc/Precision/Recall |
| `convert2submit.py` | 预测 → submit.csv |
| `pipeline.py` | 一键全流程流水线 |

### InternVL LoRA 相关

| 文件 | 说明 |
|:-----|:------|
| `convert_to_internvl_jsonl.py` | 数据 → InternVL JSONL 格式 |
| `predict_internvl.py` | InternVL 推理评估脚本 |
| `eval_internvl.py` | InternVL 批量评测脚本 |
| `InternVL/internvl_chat/shell/internvl2.5/2nd_finetune/internvl2_5_2b_mire_lora.sh` | LoRA 微调脚本 |
| `InternVL/internvl_chat/shell/data/mire_finetune.json` | 数据配置 |

### 模型权重

| 文件 | 大小 | 说明 |
|:-----|:----:|:------|
| `save_models/multimodal_v2_best.pt` | 11.4GB | 旧版（含冻结ViT权重） |
| `save_models/multimodal_v2_best_light.pt` | ~200MB | 精简版（仅可训练参数） |

---

## 五、快速启动

### 环境准备
```bash
# 依赖项（按需）
pip install torch torchvision transformers tensorboard scikit-learn
pip install easyocr opencv-python tqdm pandas
```

### OCR（已完成，后台运行）
```bash
python3 preprocess_ocr.py --resize 0.5
```

### 路线 A — BERT+ViT 训练
```bash
python3 train_multimodal_v2.py
```

### 路线 B — InternVL LoRA 微调
```bash
cd InternVL/internvl_chat && bash shell/internvl2.5/2nd_finetune/internvl2_5_2b_mire_lora.sh
```

### 评估提交
```bash
# BERT+ViT
python3 convert2submit.py --mode predict_and_convert
python3 cal_acc.py --pred predictions.csv --report

# InternVL
python3 predict_internvl.py --checkpoint work_dirs/internvl2_5_2b_mire_lora/checkpoint-xxx --split val
```

---

## 六、架构图

```
┌──────────────────────────────────────────────────────────────────┐
│                          MIRE 竞赛                               │
│        多模态电商场景分类（48类）                                 │
└──────────────────────────────────────────────────────────────────┘
                                    │
                    ┌───────────────┴───────────────┐
                    ▼                               ▼
    ┌───────────────────────────┐     ┌───────────────────────────┐
    │  路线 A: 融合分类          │     │  路线 B: 生成式分类        │
    │                           │     │                           │
    │  文本 ─→ BERT             │     │  图片 ─→ DynamicPreprocess │
    │  图片 ─→ InternViT(冻结)   │     │  OCR ──→ Prompt 拼接      │
    │  OCR  ─→ 文本拼接          │     │  指令 ─→ InternVL2.5-2B   │
    │                           │     │          + LoRA(r=16)     │
    │  投影 → 门控融合 → MLP     │     │          生成标签           │
    │  交叉熵/Focal Loss         │     │  自回归生成 Loss           │
    └───────────────────────────┘     └───────────────────────────┘
                    │                               │
                    └───────────────┬───────────────┘
                                    ▼
                    ┌───────────────────────────┐
                    │     评估 & 提交            │
                    │                           │
                    │  cal_acc.py               │
                    │   - F1 (加权)              │
                    │   - Accuracy              │
                    │   - Precision             │
                    │   - Recall                │
                    │                           │
                    │  convert2submit.py         │
                    │   → submit.csv            │
                    └───────────────────────────┘
```

---

## 七、踩坑记录

详见 `DEV_LOG.md` 和 `DEBUG_LOG.md`，核心问题：

| 问题 | 原因 | 解决 |
|:-----|:-----|:-----|
| HuggingFace 无法下载 | 阿里云网络受限 | 用 ModelScope（同属阿里，快100倍） |
| transformers 5.x 不兼容 | InternVL 代码为 4.x 编写 | 编辑 ModelScope 源文件 |
| EasyOCR 速度慢 | 高分辨率图片 + 单图处理 | resize 0.5x 加速 3x |
| 11.4GB 模型文件 | state_dict 包含冻结 ViT 权重 | save_trainable() 只保存可训练参数 |
| BN 层训练模式 | model.train() 覆盖了冻结编码器的 eval | 重写 train() 方法 |
| 后台进程被杀死 | Shell 有空闲超时 | 用 run_in_background=true |

---

## 八、预期性能

| 指标 | MIRE Baseline (Qwen2-VL-7B) | BERT+ViT (预期) | InternVL LoRA (预期) |
|:-----|:--------------------------:|:---------------:|:-------------------:|
| F1 (加权) | 0.7882 | 0.75-0.82 | 0.75-0.80 |
| Accuracy | 0.8060 | 0.76-0.84 | 0.76-0.82 |
| 训练时间 | — | ~2-3h | ~8-10h |
| 推理速度 | — | ~50ms/张 | ~500ms/张 |
| 模型大小 | 14B | ~600M trainable | 2B (15M LoRA) |

> *注：BERT+ViT 的 Focal Loss + 类别加权采样在尾部类上预计优于未做平衡的 baseline*
