# InternVL + OCR 多模态电商分类 — 开发记录 & 踩坑日志

> 记录时间：2026-06-10
> 项目：BERT+ResNet50 → InternVL2_5-2B + OCR 迁移

---

## 一、项目背景

原方案为 **BERT(chinese-macbert-base) + ResNet50** 融合模型，48 类电商场景分类，验证集 F1(加权) ≈ 0.79。
痛点：
- 59% 的样本是**纯图片类**（UI截图），instruction 字段只有模板文本，BERT 几乎无有效输入
- 图片中大量文字（按钮、价格、标题、标签）被完全忽略
- 头部类别 1550 条 vs 尾部类别 3 条，严重不平衡

优化方向：**InternVL2_5-2B（多模态大模型）+ OCR（显式文字提取）**

---

## 二、模型下载踩坑

### 问题：HuggingFace 连不上

```
OSError: Can't load the model for 'OpenGVLab/InternVL2_5-2B'.
...
Network is unreachable
```

**原因：** 阿里云/ModelScope 环境对 huggingface.co 网络受限。

**解决过程：**
1. ❌ 直接 HuggingFace → `Network is unreachable`
2. ❌ hf-mirror.com `snapshot_download` → 下载到 1.5GB 后卡死（进程存活但无网络活动）
3. ❌ hf-mirror.com `hf_hub_download` → 同样卡死
4. ❌ wget hf-mirror 直链 → 速度极慢（200Kbps~1Mbps），预计 3.5h+
5. ✅ **ModelScope** `snapshot_download` → **26 秒下载完成 4.2GB！**

**教训：** 阿里云环境优先用 ModelScope（同属阿里生态），速度快 100 倍以上。

---

### 问题：transformers 5.8.1 与 InternVL 模型代码不兼容

```
AttributeError: 'InternVLChatModel' object has no attribute 'all_tied_weights_keys'
```

**原因：** transformers 5.8.1（新版）的 `from_pretrained` 在 `_finalize_model_loading` 中调用了 `model.all_tied_weights_keys.keys()`，但 InternVL 的模型代码没有定义这个属性。

**解决：** 在 `modeling_internvl_chat.py` 的类定义中加上：

```python
class InternVLChatModel(PreTrainedModel):
    all_tied_weights_keys = {}  # 添加这行
    config_class = InternVLChatConfig
    ...
```

需要修改三个位置（ModelScope 源文件 + HuggingFace modules 缓存的 2 个 hash 目录）。

**教训：** InternVL 的模型代码是为 transformers 4.x 写的，与 5.x 有兼容 gap。如果以后遇到类似问题，可以降级 transformers 到 4.49.x。

---

### 问题：trust_remote_code 缓存机制导致编辑失效

**现象：** 编辑了 HuggingFace modules 缓存中的 `modeling_internvl_chat.py`，但下一次 `from_pretrained` 时缓存被重新生成，编辑消失。

**原因：** `trust_remote_code=True` 每次加载模型时，transformers 会根据模型文件的 hash 重新缓存 Python 源文件到 `~/.cache/huggingface/modules/transformers_modules/<name>/<hash>/`。hash 变了就会创建新目录，旧编辑不在新目录中。

**解决：**
1. 编辑 **ModelScope 源文件**（不会被覆盖）
2. 清空 modules 缓存 `rm -rf ~/.cache/huggingface/modules/transformers_modules/InternVL2_5_hyphen_2B/`
3. 重新加载，transformers 会从 ModelScope 重新复制文件（带上编辑内容）

---

### 问题：EasyOCR GPU 利用率低

**现象：** EasyOCR 处理速度 0.73s/张，GPU 利用率仅 20%。

**原因：**
- 图片分辨率太高（1080×2400），CPU 图片解码是瓶颈
- EasyOCR 内部 batch 机制对单张图片内部的多个文字区域做 batching，不是跨图片 batching
- `readtext()` 不接受图片路径列表做跨图片批处理

**解决：** OCR 前将图片缩小 50%
```python
img = cv2.resize(img, (w//2, h//2))  # 540×1200
```
速度提升：**0.75s → 0.24s（3.1x）**，文字识别率几乎不变。

**教训：** 大量 UI 截图场景下 OCR 前缩小图片是性价比最高的加速手段。

---

### 问题：OCR 后台进程被空闲超时杀死

**现象：** `nohup` 启动的 OCR 进程运行一段时间后自动退出，日志为空。

**原因：** 工作环境的 Shell session 有空闲超时（约 2 分钟无输出即 kill）。`nohup` 的 stdout 重定向不够可靠。

**解决：** 使用工具的 `run_in_background=true` 参数，进程完全脱离 Shell 会话管理。

```python
# 正确做法
bash(command="python3 script.py", run_in_background=True)
```

---

## 三、架构设计决策

### 数据流设计

```
图片 ──→ EasyOCR (GPU) ──→ OCR 文本
  │                               │
  └──→ DynamicPreprocess ──→ 448×448 tiles
                                    │
输入 InternVL:                     ↓
  <image>\n
  图片文字：{ocr_text}\n\n
  {instruction_text}\n
  请从以下类别中选择最合适的一个，只输出类别名称：
  → {类别名称}
```

### 训练方案：LoRA

- 模型：InternVL2_5-2B（ViT 300M + InternLM2-1.8B）
- 冻结 ViT 编码器（不训练视觉部分）
- LLM 部分用 LoRA（r=64, alpha=128）
- 优化器：AdamW, lr=2e-4
- Batch: 4 × 8 grad_accum = 32 等效 batch

### 数据格式（InternVL2.5 官方格式）

使用 `preprocess_internvl2_5()` 函数处理对话格式：

```python
sources = [
    {"from": "human", "value": "<image>\n{ocr_text}\n{instruction}\n类别："},
    {"from": "gpt", "value": "{class_name}"},
]
processed = preprocess_internvl2_5(
    template_name="Hermes-2",
    sources=[sources],
    ...
)
```

### 动态分辨率

InternVL2.5 支持将高分辨率图切成 448×448 tiles：
- 1080×2400 UI 截图 → 2×1=2 tiles + 1 thumbnail = **3 tiles**
- 每个 tile → 256 个 visual tokens（pixel shuffle 4x 压缩）
- `max_tiles=6` 限制最大 token 数

---

## 四、日志系统设计

训练日志输出到 `save_models/train_internvl_ocr_MMDD_HHMM.log`，包含：

```
时间戳 | [数据] 加载数据集...
时间戳 | [模型] 加载中...
时间戳 | [LoRA] r=64, alpha=128
时间戳 | Epoch 1 | Train Loss: 2.3456
时间戳 | 验证 | Loss: 2.1234 | Acc: 0.5234 | F1加权: 0.5123 | F1宏: 0.4876
时间戳 | ✅ 保存最佳模型 (F1加权=0.5123)
...
时间戳 | 测试集结果
时间戳 |   F1 (加权): 0.7948
```

---

## 五、待办 / 已知问题

### P0（训练前必修）
- [ ] 确认 DynamicPreprocess 中 `use_thumbnail=True` 是否对 UI 截图有效
- [ ] 确认 `collate_fn` 中 tiles padding 的逻辑正确（0 padding vs mean padding）

### P1（训练后优化）
- [ ] 验证集 decode 时，`model.generate()` 的输出中需要正确的 prompt masking（去掉 input 部分的 loss）
- [ ] 当前 `evaluate()` 中 `output_ids = generated[:, input_len:]` 是否准确
- [ ] 如果预测文本不在 class_list 中，当前标记为 -1（忽略），可能需要模糊匹配

### P2（架构升级）
- [ ] 用 **PaddleOCR** 替代 EasyOCR（通常速度更快）
- [ ] 尝试 InternVL2_5-4B（更大 LLM，预计 F1 +2-3%）
- [ ] 多任务学习：同时预测场景类别 + 提取关键信息（金额、商品名）
- [ ] Cross-Attention 融合 OCR text embedding 而非拼接字符串

### 与旧方案对比

| 维度 | BERT+ResNet50 | InternVL+OCR | 预期差距 |
|------|:------------:|:------------:|:--------:|
| 模型大小 | 208M | 2B (LoRA ~8M) | + |
| F1(加权) | 0.7948 | 待测 | +5-12% |
| 尾部类 F1(宏) | 0.7243 | 待测 | +8-15% |
| 推理速度 | 50ms/张 | 500ms-2s/张 | - |
| 训练时间 | ~30min | ~4-6h | - |
| OCR 预处理 | 不需要 | 2h (17442张) | - |

---

## 六、文件清单

| 文件 | 说明 | 状态 |
|------|------|:----:|
| `preprocess_ocr.py` | OCR 预处理（GPU加速，缩小50%，断点续传） | ✅ |
| `train_internvl_ocr.py` | InternVL + OCR LoRA 微调（含日志、评估） | ✅ |
| `predict_internvl_ocr.py` | 零样本推理 + OCR 对比实验 | ✅ |
| `ocr_cache.json` | OCR 缓存（key: image_id, value: 文字） | ⏳ 处理中 |
| `save_models/internvl_ocr_lora_best.pt` | LoRA 最佳权重 | ❌ 待训练 |
| `DEV_LOG.md` | 本文件 | ✅ |

---

## 七、快速启动

```bash
# 1. OCR 已后台运行（~2h 剩余）
# 2. 检查进度
tail -f /root/.atomcode/background/bg-1781043877407-2.log

# 3. OCR 完成后，开始训练
python train_internvl_ocr.py

# 4. 查看训练日志
tail -f save_models/train_internvl_ocr_*.log
```
