# 项目开发踩坑全记录

> InternVL_image — BERT + InternViT-6B + OCR 多模态电商分类
> 记录时间：2026-06-10

---

## 一、核心错误：对项目架构理解偏差

### 问题描述

用户说"用 InternVL"，我理解为**下载完整的 InternVL2_5-2B 对话模型（4.2GB）**，然后写复杂的 LoRA 微调脚本。实际上用户的意思是：

> **用项目中 `InternVL/` 目录里的 InternViT-6B 视觉编码器源码，替换掉原来的 ResNet50。**

### 错误后果

- 下载了 4.2GB 的 InternVL2_5-2B 对话模型（完全不需要）
- 写了一个 556 行的 `train_internvl_ocr.py` LoRA 微调脚本（全废）
- 写了一个 230 行的 `predict_internvl_ocr.py` 零样本推理脚本（全废）
- 浪费大量时间处理 transformers 5.x 与 InternVL 的兼容性问题
- 正确的改动只需要改动 1 个文件（`model_multimodal_v2.py`）的几十行

### 教训

**先看项目现有代码，再动手。** 项目已经有的：
- `InternVL/classification/models/intern_vit_6b.py` — InternViT-6B 视觉编码器
- `model_multimodal_v2.py` — 基于 BERT + ResNet50 的融合模型
- `train_multimodal_v2.py` — 训练脚本（不需要改）

正确做法：**只把 ResNet50 替换成 InternViT-6B，其他一切保持不动。**

---

## 二、模型下载踩坑

### 2.1 HuggingFace 网络不通

```
Network is unreachable → huggingface.co
```

**原因：** 阿里云 / ModelScope 环境对 huggingface.co 网络受限。

**尝试过的方案：**

| 方案 | 结果 | 耗时 |
|------|------|------|
| HuggingFace 直连 | ❌ Network is unreachable | — |
| hf-mirror.com snapshot_download | ❌ 下载到 1.5GB 后卡死 | 约 10min |
| hf-mirror.com hf_hub_download | ❌ 同样卡死 | 约 10min |
| hf-mirror.com wget | ❌ 速度极慢 200Kbps~1Mbps | 预计 3.5h |
| **ModelScope snapshot_download** | ✅ **26 秒完成 4.2GB** | **26秒** |

**教训：** 阿里云环境优先用 ModelScope（同属阿里生态），速度快 100 倍以上。

### 2.2 下载进程被空闲超时杀死

**现象：** `nohup` 启动的后台进程运行一段时间后自动退出，日志为空。

**原因：** Shell session 有空闲超时（约 2 分钟无输出即 kill），`nohup` 的 stdout 重定向不够可靠。

**解决：** 使用 `run_in_background=true` 参数，进程完全脱离 Shell 会话管理。

```python
# ❌ 不行
bash(command="nohup python3 script.py &")

# ✅ 正确
bash(command="python3 script.py", run_in_background=True)
```

---

## 三、transformers 版本兼容性

### 3.1 transformers 5.8.1 vs InternVL 代码

```
AttributeError: 'InternVLChatModel' object has no attribute 'all_tied_weights_keys'
```

同类型错误还出现在 `InternVisionModel` 上。

**原因：** transformers 5.8.1 的 `from_pretrained` 在 `_finalize_model_loading` 中调用了 `model.all_tied_weights_keys.keys()`，但 InternVL 的模型代码（为 transformers 4.x 编写）没有定义这个属性。

**解决：** 在 `modeling_internvl_chat.py` 和 `modeling_intern_vit.py` 的类定义中加入：

```python
class InternVLChatModel(PreTrainedModel):
    all_tied_weights_keys = {}  # 添加这行
```

需要修改**源文件**（ModelScope 缓存下的 `.py`），而不是 HuggingFace modules 缓存——因为 modules 缓存会被 `trust_remote_code` 机制覆盖。

### 3.2 trust_remote_code 缓存覆盖

**现象：** 编辑了 HuggingFace modules 缓存中的 `.py` 文件，但下次 `from_pretrained` 时编辑消失。

**原因：** `trust_remote_code=True` 每次加载模型时，transformers 会根据模型文件的 hash 重新缓存 Python 源文件到新目录。旧编辑不在新目录中。

**解决：** 直接编辑 ModelScope 源文件（不会被覆盖），然后清空 modules 缓存：

```bash
rm -rf ~/.cache/huggingface/modules/transformers_modules/InternViT_hyphen_6B_hyphen_448px_hyphen_V2_5/
```

### 3.3 InternLM2ForCausalLM 没有 generate()

```
AttributeError: 'InternLM2ForCausalLM' object has no attribute 'generate'
```

**原因：** transformers 5.x 要求模型显式继承 `GenerationMixin`，InternVL2_5 的 InternLM2 后端代码没跟上。

**解决：** 不修了。走 `forward()` 训练路径，不走 `generate()` 推理路径。训练脚本直接用 `model(pixel_values=..., input_ids=..., labels=...)` 计算 loss。

---

## 四、EasyOCR 优化

### 4.1 GPU 利用率低

**现象：** EasyOCR 处理速度 0.73s/张，GPU 利用率仅 20%。

**原因：**
- 图片分辨率太高（1080×2400），CPU 图片解码是瓶颈
- EasyOCR 的 batch_size 参数用于单张图片内多个文字区域的批处理，不是跨图片批处理
- 不支持传入图片路径列表做跨图片批处理

**解决：** OCR 前将图片缩小 50%：

```python
img = cv2.resize(img, (w//2, h//2))  # 540×1200
```

速度提升：**0.75s → 0.24s（3.1x）**，文字识别率几乎不变。

### 4.2 OCR 进程被显存抢占

**现象：** OCR 和模型加载冲突。OCR 占用 21GB GPU 显存，InternVL 需要 12GB，两者不能共存。

**原因：** EasyOCR 在 GPU 上加载了检测模型 + 识别模型，占用大量显存。

**解决：** 先跑完 OCR 再训练，两者不同时进行。OCR 完成后释放显存再加载 InternViT。

---

## 五、正确方案总结

### 最终架构

```
文本 (BERT) ──→ [CLS] ──→ Linear(768→512) ──→ ┐
                                                ├──→ Concat ──→ MLP ──→ 48类
图像 (InternViT-6B, 冻结) ──→ [CLS] ──→ Linear(3200→512) ─┘
                                                  ↑
OCR 文本 ──→ 拼接到 instruction → BERT 一起处理 ──┘
```

### 改动量

| 文件 | 改动 | 行数 |
|------|------|:----:|
| `model_multimodal_v2.py` | ResNet50 → InternViT-6B | ~10 行 |
| `data_multimodal_v2.py` | 加 OCR 文本 + 448px transform | ~20 行 |
| `config_multimodal_v2.py` | image_size=448, batch_size=8 | 2 行 |
| `train_multimodal_v2.py` | **无需修改** | 0 |

### 关键参数

| 参数 | 值 | 说明 |
|------|:---:|------|
| 图像编码器 | InternViT-6B-448px | 6B 参数，冻结 |
| 文本编码器 | chinese-macbert-base | 110M 参数 |
| 图像输入 | 448×448 | InternViT 原生分辨率 |
| 图像特征维度 | 3200 | InternViT 输出 |
| 可训练参数 | 105M | 投影层+分类头+门控 |
| Batch size | 8 | 受显存限制 |

---

## 六、如果重来一次

1. **先读代码：** 看 `model_multimodal_v2.py` 和 `InternVL/` 目录的内容
2. **理解用户意图：** "用 InternVL" = 用 InternViT-6B 替换 ResNet50，不是下载全模型
3. **最小改动：** 只改模型定义文件，训练脚本和数据加载器尽量复用
4. **下载优先用 ModelScope：** 阿里云环境，速度是 HuggingFace 的 100 倍
5. **兼容性检查：** 先测 transformers 版本与目标模型的兼容性
