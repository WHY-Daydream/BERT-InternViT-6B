# 断点续训说明

## 适用场景

训练过程中实例意外关闭（超时、重启、网络断开等），再次启动训练时自动从中断处继续，无需任何手动操作。

## 涉及的代码文件

| 文件 | 作用 |
|:---|---|
| `train_multimodal_v2.py` | 训练主脚本，内含 checkpoint 检测与加载逻辑 |
| `model_multimodal_v2.py` | 模型定义，内含 `save_trainable()` / `load_trainable_from_state()` |
| `config_multimodal_v2.py` | 配置文件，定义 `model_save_path` |

## 工作原理

### 1. 训练启动时自动检测

```python
start_epoch = 0
best_f1 = 0.0
if os.path.exists(conf.model_save_path):
    ckpt = torch.load(conf.model_save_path, map_location="cpu", weights_only=True)
    if "model_state" in ckpt:
        # 新格式：含 optimizer + scheduler + epoch + best_f1
        model.load_trainable_from_state(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt.get("epoch", 0)
        best_f1 = ckpt.get("best_f1", 0.0)
```

成功时输出：`✅ 已加载完整训练状态 (epoch=7, best_f1=0.7971)`

### 2. Checkpoint 保存了什么

文件：`save_models/multimodal_v2_best.pt`

| 键 | 内容 |
|:---|---|
| `model_state` | 可训练参数（215 组，共 ~105M 参数） |
| `optimizer_state` | AdamW 优化器状态（动量、方差） |
| `scheduler_state` | LR 调度器状态（warmup + cosine 进度） |
| `epoch` | 已完成的 epoch 数 |
| `best_f1` | 历史最佳 F1(加权) 值 |

### 3. 保存时机

每个 epoch 验证后，如果 `F1(加权) > 历史最佳` 则覆盖保存。

```python
if weighted_f1 > best_f1:
    best_f1 = weighted_f1
    model.save_trainable(
        conf.model_save_path,
        optimizer=optimizer, scheduler=scheduler,
        epoch=epoch + 1, best_f1=best_f1,
    )
```

### 4. 恢复后自动推进 LR Scheduler

如果加载的 checkpoint 是旧格式（无 scheduler 状态），会跳过已完成的 warmup 步数，避免 LR 突变：

```python
steps_to_skip = start_epoch * len(train_loader)
for _ in range(min(steps_to_skip, warmup_steps)):
    scheduler.step()
```

## 操作方式

### 首次训练
```bash
python train_multimodal_v2.py
```

### 实例重启后续训（断点续传）
```bash
python train_multimodal_v2.py
```

**完全相同的命令。** 脚本会自动检测 `save_models/multimodal_v2_best.pt`，从中断处恢复。

### 从头重训（清除 checkpoint）
```bash
rm save_models/multimodal_v2_best.pt
python train_multimodal_v2.py
```

## 验证方法

启动训练后查看第一行输出：

```
检测到已有模型: save_models/multimodal_v2_best.pt (400.5MB)
✅ 已加载完整训练状态 (epoch=7, best_f1=0.7971)
开始训练... (从 epoch 8/20 继续)
```

如果显示 `从头训练` 则表示未检测到 checkpoint。

## 当前训练状态（最新）

| Epoch | F1(加权) | 说明 |
|:---:|:---:|:---|
| 1 | 0.6898 | |
| 2 | 0.7058 | |
| 3 | 0.7480 | |
| 4 | 0.7799 | |
| 5 | 0.7753 | 未提升 |
| 6 | 0.7961 | |
| **7** | **0.7971** | **🏆 最佳** |
| 8+ | 训练中 | |

---

*最后更新：基于 `train_multimodal_v2.py` 代码分析*
