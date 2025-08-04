import torch
import torch.nn as nn
from uer.layers.transformer import TransformerLayer
from uer.layers.layer_norm import LayerNorm, T5LayerNorm
from uer.layers.relative_position_embedding import RelativePositionEmbedding

import torch.nn.functional as F

class TransformerEncoder(nn.Module):
    """
    BERT encoder exploits 12 or 24 transformer layers to extract features.
    """
    def __init__(self, args):
        super(TransformerEncoder, self).__init__()
        self.mask = args.mask
        self.layers_num = args.layers_num
        self.parameter_sharing = args.parameter_sharing
        self.factorized_embedding_parameterization = args.factorized_embedding_parameterization
        self.layernorm_positioning = args.layernorm_positioning
        self.relative_position_embedding = args.relative_position_embedding
        self.has_residual_attention = args.has_residual_attention

        has_bias = bool(1 - args.remove_transformer_bias)

        if self.factorized_embedding_parameterization:
            self.linear = nn.Linear(args.emb_size, args.hidden_size)

        if self.parameter_sharing:
            self.transformer = TransformerLayer(args)
        else:
            self.transformer = nn.ModuleList(
                [TransformerLayer(args) for _ in range(self.layers_num)]
            )
        if self.layernorm_positioning == "pre":
            if args.layernorm == "t5":
                self.layer_norm = T5LayerNorm(args.hidden_size)
            else:
                self.layer_norm = LayerNorm(args.hidden_size)

        if self.relative_position_embedding:
            self.relative_pos_emb = RelativePositionEmbedding(bidirectional=True, heads_num=args.heads_num,
                                                              num_buckets=args.relative_attention_buckets_num)


    def forward(self, emb, seg):
        """
        Args:
            emb: [batch_size x seq_length x emb_size]
            seg: [batch_size x seq_length]
        Returns:
            hidden: [batch_size x seq_length x hidden_size]
        """
        if self.factorized_embedding_parameterization:
            emb = self.linear(emb)

        batch_size, seq_length, _ = emb.size()
        # Generate mask according to segment indicators.
        # mask: [batch_size x 1 x seq_length x seq_length]
        if self.mask == "fully_visible":
            mask = (seg > 0). \
                unsqueeze(1). \
                repeat(1, seq_length, 1). \
                unsqueeze(1)
            mask = mask.float()
            mask = (1.0 - mask) * -10000.0
        elif self.mask == "causal":
            mask = torch.ones(seq_length, seq_length, device=emb.device)
            mask = torch.tril(mask)
            mask = (1.0 - mask) * -10000
            mask = mask.repeat(batch_size, 1, 1, 1)
        else:
            mask_a = (seg == 1). \
                unsqueeze(1). \
                repeat(1, seq_length, 1). \
                unsqueeze(1).float()

            mask_b = (seg > 0). \
                unsqueeze(1). \
                repeat(1, seq_length, 1). \
                unsqueeze(1).float()

            mask_tril = torch.ones(seq_length, seq_length, device=emb.device)
            mask_tril = torch.tril(mask_tril)
            mask_tril = mask_tril.repeat(batch_size, 1, 1, 1)

            mask = (mask_a + mask_b + mask_tril >= 2).float()
            mask = (1.0 - mask) * -10000.0

        hidden = emb

        if self.relative_position_embedding:
            position_bias = self.relative_pos_emb(hidden, hidden)
        else:
            position_bias = None

        prev_attn = None

        for i in range(self.layers_num):
            if self.parameter_sharing:
                hidden, prev_attn = self.transformer(hidden, mask, position_bias=position_bias,
                                                        has_residual_attention=self.has_residual_attention,
                                                        prev_attn=prev_attn)
            else:
                hidden, prev_attn = self.transformer[i](hidden, mask, position_bias=position_bias,
                                                        has_residual_attention=self.has_residual_attention,
                                                        prev_attn=prev_attn)

        if self.layernorm_positioning == "pre":
            return self.layer_norm(hidden)
        else:
            return hidden

class Conv(torch.nn.Module):
    def __init__(self, in_ch, out_ch, activation, k=1, s=1, p=0):
        super().__init__()
        self.conv = torch.nn.Conv2d(in_ch, out_ch, k, s, p, bias=False)
        self.norm = torch.nn.BatchNorm2d(out_ch, eps=1E-6)
        self.relu = activation

    def forward(self, x):
        return self.relu(self.norm(self.conv(x)))

    def fuse_forward(self, x):
        return self.relu(self.conv(x))

# class LiteMLA(torch.nn.Module):
#     def __init__(self, args):
#         super().__init__()
#         self.hidden_size = args.hidden_size
#         self.heads_num = args.heads_num
#         self.dim = args.hidden_size // args.heads_num
#         self.eps = 1.0e-15
#         self.scales = (5,)  # 可调整的多尺度参数
#
#         # QKV 投影层
#         self.qkv = torch.nn.Conv1d(args.hidden_size, 3 * self.hidden_size, kernel_size=1, bias=False)
#
#         # 多尺度卷积模块
#         self.aggreg = torch.nn.ModuleList([
#             torch.nn.Sequential(
#                 torch.nn.Conv1d(3 * self.hidden_size, 3 * self.hidden_size, kernel_size=scale, padding=scale // 2,
#                                 groups=3 * self.hidden_size, bias=False),
#                 torch.nn.Conv1d(3 * self.hidden_size, 3 * self.hidden_size, kernel_size=1, groups=self.heads_num,
#                                 bias=False)
#             ) for scale in self.scales
#         ])
#
#         # 激活函数
#         self.kernel_func = torch.nn.GELU()
#
#         # 输出投影层
#         self.proj = torch.nn.Conv1d(3 * self.hidden_size * (1 + len(self.scales)), args.hidden_size, kernel_size=1)
#
#         # Dropout
#         self.dropout = torch.nn.Dropout(0.1)
#
#     def forward(self, x):
#         B, L, C = x.size()  # 输入形状：[B, L, C]
#
#         # 验证输入维度
#         assert C == self.hidden_size, f"Input dimension {C} does not match hidden_size {self.hidden_size}"
#
#         # 转置为 [B, C, L] 并生成 QKV
#         qkv = self.qkv(x.transpose(1, 2))  # [B, C, L] -> [B, 3 * hidden_size, L]
#
#         # 多尺度 QKV
#         multi_scale_qkv = [qkv]
#         for op in self.aggreg:
#             multi_scale_qkv.append(op(qkv))  # 每个 op 输出 [B, 3 * hidden_size, L]
#
#         # 拼接多尺度结果
#         multi_scale_qkv = torch.cat(multi_scale_qkv, dim=1)  # [B, 6 * hidden_size, L]
#
#         # 应用激活函数
#         out = self.kernel_func(multi_scale_qkv)  # [B, 6 * hidden_size, L]
#
#         # 投影到 hidden_size
#         out = self.proj(out)  # [B, hidden_size, L]
#
#         # Dropout
#         out = self.dropout(out)
#
#         # 转回 [B, L, hidden_size]
#         out = out.transpose(1, 2)  # [B, L, hidden_size]
#
#         return out


class LiteMLA(torch.nn.Module):
    def __init__(self, args):
        super().__init__()
        self.hidden_size = args.hidden_size
        self.heads_num = args.heads_num
        self.dim = args.hidden_size // args.heads_num
        self.eps = 1.0e-15
        self.scales = (5,)  # 可调整的多尺度参数

        # QKV 投影层
        self.qkv = torch.nn.Conv1d(args.hidden_size, 3 * self.hidden_size, kernel_size=1, bias=False)

        # 多尺度卷积模块
        self.aggreg = torch.nn.ModuleList([
            torch.nn.Sequential(
                torch.nn.Conv1d(3 * self.hidden_size, 3 * self.hidden_size, kernel_size=scale, padding=scale // 2,
                                groups=3 * self.hidden_size, bias=False),
                torch.nn.Conv1d(3 * self.hidden_size, 3 * self.hidden_size, kernel_size=1, groups=self.heads_num,
                                bias=False)
            ) for scale in self.scales
        ])

        # 激活函数，改为ReLU
        self.kernel_func = torch.nn.ReLU()

        # 输出投影层
        self.proj = torch.nn.Conv1d(3 * self.hidden_size * (1 + len(self.scales)), args.hidden_size, kernel_size=1)

        # Dropout
        self.dropout = torch.nn.Dropout(0.1)

    def forward(self, x):
        B, L, C = x.size()  # 输入形状：[B, L, C]

        # 验证输入维度
        assert C == self.hidden_size, f"Input dimension {C} does not match hidden_size {self.hidden_size}"

        # 转置为 [B, C, L] 并生成 QKV
        qkv = self.qkv(x.transpose(1, 2))  # [B, C, L] -> [B, 3 * hidden_size, L]

        # 多尺度 QKV
        multi_scale_qkv = [qkv]
        for op in self.aggreg:
            multi_scale_qkv.append(op(qkv))  # 每个 op 输出 [B, 3 * hidden_size, L]

        # 拼接多尺度结果
        multi_scale_qkv = torch.cat(multi_scale_qkv, dim=1)  # [B, 6 * hidden_size, L]

        # 应用 ReLU 激活函数
        out = self.kernel_func(multi_scale_qkv)  # [B, 6 * hidden_size, L]

        # 投影到 hidden_size
        out = self.proj(out)  # [B, hidden_size, L]

        # Dropout
        out = self.dropout(out)

        # 转回 [B, L, hidden_size]
        out = out.transpose(1, 2)  # [B, L, hidden_size]

        return out




class TransformerEncoderWithLiteMLA(nn.Module):
    """
    BERT encoder with LiteMLA (enhanced attention mechanism).
    """

    def __init__(self, args):
        super(TransformerEncoderWithLiteMLA, self).__init__()
        self.mask = args.mask
        self.layers_num = args.layers_num
        self.parameter_sharing = args.parameter_sharing
        self.factorized_embedding_parameterization = args.factorized_embedding_parameterization
        self.layernorm_positioning = args.layernorm_positioning
        self.relative_position_embedding = args.relative_position_embedding
        self.has_residual_attention = args.has_residual_attention

        has_bias = bool(1 - args.remove_transformer_bias)

        if self.factorized_embedding_parameterization:
            self.linear = nn.Linear(args.emb_size, args.hidden_size)

        if self.parameter_sharing:
            self.transformer = TransformerLayer(args)
        else:
            self.transformer = nn.ModuleList(
                [TransformerLayer(args) for _ in range(self.layers_num)]
            )

        if self.layernorm_positioning == "pre":
            if args.layernorm == "t5":
                self.layer_norm = T5LayerNorm(args.hidden_size)
            else:
                self.layer_norm = LayerNorm(args.hidden_size)

        if self.relative_position_embedding:
            self.relative_pos_emb = RelativePositionEmbedding(bidirectional=True, heads_num=args.heads_num,
                                                              num_buckets=args.relative_attention_buckets_num)

        # 添加 LiteMLA 模块
        self.litemla = LiteMLA(args)

    def forward(self, emb, seg):
        """
        Args:
            emb: [batch_size x seq_length x emb_size]
            seg: [batch_size x seq_length]
        Returns:
            hidden: [batch_size x seq_length x hidden_size]
        """
        if self.factorized_embedding_parameterization:
            emb = self.linear(emb)

        batch_size, seq_length, _ = emb.size()
        # Generate mask according to segment indicators.
        # mask: [batch_size x 1 x seq_length x seq_length]
        if self.mask == "fully_visible":
            mask = (seg > 0). \
                unsqueeze(1). \
                repeat(1, seq_length, 1). \
                unsqueeze(1)
            mask = mask.float()
            mask = (1.0 - mask) * -10000.0
        elif self.mask == "causal":
            mask = torch.ones(seq_length, seq_length, device=emb.device)
            mask = torch.tril(mask)
            mask = (1.0 - mask) * -10000
            mask = mask.repeat(batch_size, 1, 1, 1)
        else:
            mask_a = (seg == 1). \
                unsqueeze(1). \
                repeat(1, seq_length, 1). \
                unsqueeze(1).float()

            mask_b = (seg > 0). \
                unsqueeze(1). \
                repeat(1, seq_length, 1). \
                unsqueeze(1).float()

            mask_tril = torch.ones(seq_length, seq_length, device=emb.device)
            mask_tril = torch.tril(mask_tril)
            mask_tril = mask_tril.repeat(batch_size, 1, 1, 1)

            mask = (mask_a + mask_b + mask_tril >= 2).float()
            mask = (1.0 - mask) * -10000.0

        hidden = emb

        if self.relative_position_embedding:
            position_bias = self.relative_pos_emb(hidden, hidden)
        else:
            position_bias = None

        prev_attn = None

        for i in range(self.layers_num):
            if self.parameter_sharing:
                hidden, prev_attn = self.transformer(hidden, mask, position_bias=position_bias,
                                                     has_residual_attention=self.has_residual_attention,
                                                     prev_attn=prev_attn)
            else:
                hidden, prev_attn = self.transformer[i](hidden, mask, position_bias=position_bias,
                                                        has_residual_attention=self.has_residual_attention,
                                                        prev_attn=prev_attn)

            # 在每个 transformer 层后使用 LiteMLA 来增强注意力
            hidden = self.litemla(hidden)  # LiteMLA 增强

        if self.layernorm_positioning == "pre":
            return self.layer_norm(hidden)
        else:
            return hidden
