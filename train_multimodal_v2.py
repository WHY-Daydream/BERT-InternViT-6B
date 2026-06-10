"""
多模态训练脚本 V2
BERT(文本) + ResNet50(图像) 融合训练
"""

import os
import time
import json
import csv
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import f1_score, accuracy_score, classification_report

from config_multimodal_v2 import Config
from data_multimodal_v2 import build_dataloaders, MultimodalDatasetV2, collate_fn, build_text
from model_multimodal_v2 import MultimodalClassifierV2, TextOnlyV2, ImageOnlyV2
from transformers import BertTokenizer


class FocalLoss(nn.Module):
    """Focal Loss 解决类别不平衡"""
    def __init__(self, weight=None, gamma=2.0, alpha=0.25, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.weight = weight
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.weight, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


@torch.no_grad()
def evaluate(model, dataloader, device, config=None):
    model.eval()
    all_preds, all_labels = [], []

    for batch in tqdm(dataloader, desc="Evaluating"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        logits = model(input_ids, attention_mask, images)
        preds = torch.argmax(logits, dim=-1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_preds)
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted")
    macro_f1 = f1_score(all_labels, all_preds, average="macro")

    report = None
    if config:
        report = classification_report(
            all_labels, all_preds, labels=list(range(len(config.class_list))),
            target_names=config.class_list,
            digits=4, zero_division=0,
        )
    return report, weighted_f1, accuracy, macro_f1


def train():
    conf = Config()
    os.makedirs(conf.save_dir, exist_ok=True)

    print(f"设备: {conf.device} | 类别: {conf.num_classes} | max_length: {conf.max_text_length}")

    # 数据
    print("\n加载数据...")
    train_loader, val_loader, test_loader = build_dataloaders(conf)

    # 模型
    print("\n构建模型...")
    model = MultimodalClassifierV2(conf).to(conf.device)

    # 分层学习率（先创建 optimizer，因为 checkpoint 可能含 optimizer 状态）
    text_params = []
    image_params = []
    other_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "text_encoder" in name:
            text_params.append(p)
        elif "image_encoder" in name:
            image_params.append(p)
        else:
            other_params.append(p)

    optimizer = AdamW([
        {"params": text_params, "lr": conf.text_lr},
        {"params": image_params, "lr": conf.image_lr},
        {"params": other_params, "lr": conf.learning_rate * 10},
    ], weight_decay=conf.weight_decay)

    # 加载已有 checkpoint 继续训练（CPU 加载避免 OOM）
    start_epoch = 0
    best_f1 = 0.0
    if os.path.exists(conf.model_save_path):
        ckpt_size = os.path.getsize(conf.model_save_path)
        print(f"检测到已有模型: {conf.model_save_path} ({ckpt_size/1024**2:.1f}MB)")
        try:
            ckpt = torch.load(conf.model_save_path, map_location="cpu", weights_only=True)

            # 支持两种格式：含 optimizer 的新格式 / 纯 model state_dict（旧格式）
            if "model_state" in ckpt:
                # 新格式：含 optimizer + scheduler + epoch + best_f1
                model.load_trainable_from_state(ckpt["model_state"])
                if "optimizer_state" in ckpt:
                    optimizer.load_state_dict(ckpt["optimizer_state"])
                start_epoch = ckpt.get("epoch", 0)
                best_f1 = ckpt.get("best_f1", 0.0)
                print(f"✅ 已加载完整训练状态 (epoch={start_epoch}, best_f1={best_f1:.4f})")
            else:
                # 旧格式：纯 model state_dict（仅可训练参数）
                model.load_trainable(conf.model_save_path)
                print(f"✅ 已加载模型权重，继续训练")
        except Exception as e:
            print(f"  ⚠ 加载失败: {e}，从头训练")
    else:
        print("未找到已有模型，从头训练")

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数: {total:,} | 可训练: {trainable:,}")

    # 损失函数（Focal Loss 解决类别不平衡）
    label_weights = conf.get_label_weights().to(conf.device)
    # 对权重做平方根缩放，避免尾部类权重过大导致 loss 震荡
    label_weights = label_weights ** 0.5
    criterion = FocalLoss(weight=label_weights, gamma=2.0, alpha=0.25)

    # 学习率调度（warmup + 平滑余弦衰减，无重启）
    total_steps = len(train_loader) * conf.num_epochs
    warmup_steps = int(total_steps * conf.warmup_ratio)

    warmup_scheduler = LinearLR(optimizer, start_factor=0.1, total_iters=warmup_steps)
    cosine_scheduler = CosineAnnealingLR(
        optimizer, T_max=total_steps - warmup_steps, eta_min=1e-6
    )
    scheduler = SequentialLR(
        optimizer, schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_steps]
    )

    # 如果加载了旧格式 checkpoint（无 scheduler 状态），跳过已完成的 warmup 步数
    steps_to_skip = start_epoch * len(train_loader)
    for _ in range(min(steps_to_skip, warmup_steps)):
        scheduler.step()

    # 训练
    print(f"\n开始训练... (从 epoch {start_epoch+1}/{conf.num_epochs} 继续)")
    no_improve = 0
    patience = 7  # 加大耐心值

    for epoch in range(start_epoch, conf.num_epochs):
        model.train()
        total_loss = 0.0
        epoch_start = time.time()

        progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{conf.num_epochs}")

        for batch in progress:
            input_ids = batch["input_ids"].to(conf.device)
            attention_mask = batch["attention_mask"].to(conf.device)
            images = batch["image"].to(conf.device)
            labels = batch["label"].to(conf.device)

            logits = model(input_ids, attention_mask, images)
            loss = criterion(logits, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

            total_loss += loss.item()
            lr_now = optimizer.param_groups[0]['lr']
            progress.set_postfix({"loss": f"{loss.item():.4f}", "lr": f"{lr_now:.2e}"})

        # 验证
        report, weighted_f1, accuracy, macro_f1 = evaluate(
            model, val_loader, conf.device, conf
        )

        elapsed = time.time() - epoch_start
        avg_loss = total_loss / len(train_loader)
        print(f"\nEpoch {epoch+1} | {elapsed:.0f}s | Loss: {avg_loss:.4f}")
        print(f"验证 -> F1(加权): {weighted_f1:.4f} | F1(宏): {macro_f1:.4f} | Acc: {accuracy:.4f}")

        if weighted_f1 > best_f1:
            best_f1 = weighted_f1
            model.save_trainable(
                conf.model_save_path,
                optimizer=optimizer, scheduler=scheduler,
                epoch=epoch + 1, best_f1=best_f1,
            )
            print(f"✅ 保存最佳模型 (F1={best_f1:.4f})")
            no_improve = 0
        else:
            no_improve += 1
            print(f"F1未提升 ({no_improve}/{patience})")

        if no_improve >= patience:
            print("🛑 早停触发")
            break

    # 测试集
    print("\n" + "=" * 50)
    print("测试集评估...")
    # 从 checkpoint 重新加载最佳模型
    ckpt = torch.load(conf.model_save_path, map_location="cpu", weights_only=True)
    model_state = ckpt["model_state"] if "model_state" in ckpt else ckpt
    model.load_trainable_from_state(model_state)
    report, test_f1, test_acc, test_macro = evaluate(model, test_loader, conf.device, conf)
    print(f"测试 -> F1(加权): {test_f1:.4f} | F1(宏): {test_macro:.4f} | Acc: {test_acc:.4f}")
    print(f"\n报告:\n{report}")

    # 预测CSV
    print("\n生成预测结果...")
    with open(conf.data_path, encoding="utf-8") as f:
        all_data = json.load(f)

    tokenizer = BertTokenizer.from_pretrained(conf.text_encoder_path)
    all_dataset = MultimodalDatasetV2(all_data, conf, tokenizer, is_train=False)
    all_loader = DataLoader(
        all_dataset, batch_size=conf.batch_size * 2,
        shuffle=False, collate_fn=collate_fn, num_workers=4,
    )

    model.eval()
    predictions = []
    for batch in tqdm(all_loader, desc="Predicting"):
        input_ids = batch["input_ids"].to(conf.device)
        attention_mask = batch["attention_mask"].to(conf.device)
        images = batch["image"].to(conf.device)
        logits = model(input_ids, attention_mask, images)
        preds = torch.argmax(logits, dim=-1)
        for i, p in enumerate(preds.cpu().numpy()):
            predictions.append({"id": batch["id"][i], "predict": conf.class_list[p]})

    with open(conf.prediction_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "predict"])
        writer.writeheader()
        writer.writerows(predictions)

    print(f"结果: {conf.prediction_path} ({len(predictions)} 条)")
    return test_f1


if __name__ == "__main__":
    train()
