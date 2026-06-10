"""
多模态分类模型：BERT(文本) + InternViT-6B(图像) + OCR 融合
用于电商图片场景分类 + 对话意图分类（48类）
"""

import torch
import torch.nn as nn
from transformers import BertModel, AutoModel
import warnings
warnings.filterwarnings("ignore")


class MultimodalClassifierV2(nn.Module):
    """图文融合分类器（BERT + InternViT-6B + OCR）"""

    def __init__(self, config):
        super().__init__()
        self.config = config

        # ===== 文本编码器 (BERT) =====
        self.text_encoder = BertModel.from_pretrained(config.text_encoder_path)
        self.text_dim = self.text_encoder.config.hidden_size  # 768

        # ===== 图像编码器 (InternViT-6B, 冻结) =====
        vit_path = "/mnt/workspace/.cache/modelscope/OpenGVLab/InternViT-6B-448px-V2_5"
        self.image_encoder = AutoModel.from_pretrained(
            vit_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        self.image_dim = self.image_encoder.config.hidden_size  # 3200
        # 冻结 InternViT
        for param in self.image_encoder.parameters():
            param.requires_grad = False
        self.image_encoder.eval()

        # ===== 模态投影到统一维度 =====
        proj_dim = 512
        self.text_proj = nn.Sequential(
            nn.Linear(self.text_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.image_proj = nn.Sequential(
            nn.Linear(self.image_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(0.2),
        )

        # ===== 融合分类器 =====
        self.classifier = nn.Sequential(
            nn.Linear(proj_dim * 2, proj_dim),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(proj_dim, proj_dim // 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(proj_dim // 2, config.num_classes),
        )

        # ===== 模态门控权重 =====
        self.text_gate = nn.Parameter(torch.tensor(0.5))
        self.image_gate = nn.Parameter(torch.tensor(0.5))

    def save_trainable(self, path, optimizer=None, scheduler=None, epoch=None, best_f1=None):
        """保存可训练参数 + 优化器/调度器状态（支持断点续训）"""
        state = {k: v for k, v in self.state_dict().items() if k in self._trainable_keys()}
        save_dict = {"model_state": state}
        if optimizer is not None:
            save_dict["optimizer_state"] = optimizer.state_dict()
        if scheduler is not None:
            save_dict["scheduler_state"] = scheduler.state_dict()
        if epoch is not None:
            save_dict["epoch"] = epoch
        if best_f1 is not None:
            save_dict["best_f1"] = best_f1
        save_dict["num_trainable_keys"] = len(state)
        torch.save(save_dict, path)
        print(f"  模型保存 ({len(state)} trainable keys, epoch={epoch}, best_f1={best_f1}) -> {path}")

    def _freeze_encoder_bn(self):
        """确保冻结的编码器 BN 层保持在 eval 状态"""
        self.image_encoder.eval()

    def train(self, mode=True):
        """重写 train()，确保冻结的编码器保持在 eval 状态"""
        super().train(mode)
        self._freeze_encoder_bn()
        return self

    def _trainable_keys(self):
        return {n for n, p in self.named_parameters() if p.requires_grad}

    def load_trainable(self, path, map_location=None, strict=False):
        """加载可训练参数，忽略缺失的冻结键"""
        state = torch.load(path, map_location=map_location, weights_only=True)
        # 只加载当前模型存在的可训练键
        valid = {k: v for k, v in state.items() if k in self.state_dict() and self.state_dict()[k].shape == v.shape}
        missing = set(state.keys()) - set(valid.keys())
        if missing:
            print(f"  跳过 {len(missing)} 个不匹配的键")
        self.load_state_dict(valid, strict=False)
        print(f"  模型加载: {len(valid)} keys from {path}")

    def load_trainable_from_state(self, state, strict=False):
        """从 state dict 中加载可训练参数（用于恢复断点续训）"""
        valid = {k: v for k, v in state.items() if k in self.state_dict() and self.state_dict()[k].shape == v.shape}
        missing = set(state.keys()) - set(valid.keys())
        if missing:
            print(f"  跳过 {len(missing)} 个不匹配的键")
        self.load_state_dict(valid, strict=strict)
        print(f"  模型状态恢复: {len(valid)} keys")


    def forward(self, input_ids, attention_mask, images):
        # === 文本特征 ===
        text_out = self.text_encoder(
            input_ids=input_ids, attention_mask=attention_mask
        )
        text_feat = text_out.last_hidden_state[:, 0, :]  # [CLS]
        text_feat = self.text_proj(text_feat)

        # === 图像特征 (InternViT) ===
        with torch.no_grad():
            # 确保图片 dtype 与 InternViT 权重一致（bfloat16）
            images = images.to(dtype=next(self.image_encoder.parameters()).dtype)
            outputs = self.image_encoder(images)
            # InternViT 返回 BaseModelOutputWithPooling，取 pooler_output
            image_feat = outputs.pooler_output  # (B, 3200)
        image_feat = self.image_proj(image_feat.to(dtype=torch.float32))

        # === 门控融合 ===
        tg = torch.sigmoid(self.text_gate)
        ig = torch.sigmoid(self.image_gate)
        fused = torch.cat([tg * text_feat, ig * image_feat], dim=-1)

        # === 分类 ===
        logits = self.classifier(fused)
        return logits


class TextOnlyV2(nn.Module):
    """纯文本基线"""
    def __init__(self, config):
        super().__init__()
        self.bert = BertModel.from_pretrained(config.text_encoder_path)
        self.classifier = nn.Linear(self.bert.config.hidden_size, config.num_classes)

    def forward(self, input_ids, attention_mask, images=None):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return self.classifier(out.last_hidden_state[:, 0, :])


class ImageOnlyV2(nn.Module):
    """纯图像基线（InternViT-6B）"""
    def __init__(self, config):
        super().__init__()
        vit_path = "/mnt/workspace/.cache/modelscope/OpenGVLab/InternViT-6B-448px-V2_5"
        self.encoder = AutoModel.from_pretrained(
            vit_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(3200, 1024),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(1024, config.num_classes),
        )

    def forward(self, images, input_ids=None, attention_mask=None):
        with torch.no_grad():
            images = images.to(dtype=next(self.encoder.parameters()).dtype)
            outputs = self.encoder(images)
            feat = outputs.pooler_output
        return self.classifier(feat.to(dtype=torch.float32))


if __name__ == "__main__":
    from config_multimodal_v2 import Config
    conf = Config()
    model = MultimodalClassifierV2(conf)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数: {total:,}, 可训练: {trainable:,}")
