import argparse
from uer.embeddings import *
from uer.layers import *
from uer.encoders import *
from uer.utils.vocab import Vocab
from uer.utils.constants import *
from uer.utils import *
from uer.utils.optimizers import *
from uer.utils.config import load_hyperparam
from uer.utils.seed import set_seed
from uer.model_saver import save_model
from uer.opts import finetune_opts
import tqdm
import numpy as np
from run_classifier import (count_labels_num,load_or_initialize_parameters,build_optimizer,batch_loader,read_dataset,
                            train_model,evaluate,add_parser)
# from torch.utils.tensorboard import SummaryWriter
# writer = SummaryWriter(log_dir=r"D:\GO\ET-BERT-main\fine_tuning\logs\embedding_analysis")


import torch
import torch.nn as nn
import torch.nn.functional as F
import random

from collections import Counter
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import os


class CrossEntropyWithSoftmaxLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=1.5):
        super(CrossEntropyWithSoftmaxLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        # 先进行 Softmax 操作
        probs = F.softmax(logits, dim=-1)
        log_probs = torch.log(probs)

        # 计算交叉熵损失
        ce_loss = F.nll_loss(log_probs, targets, reduction='none')

        # 计算 focal loss 中的 pt
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        return focal_loss.mean()


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(reduction="none")

    def forward(self, logits, targets):
        ce_loss = self.ce(logits, targets)
        pt = torch.exp(-ce_loss)
        loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return loss.mean()



class MultiHeadAttentionPooling(nn.Module):
    def __init__(self, hidden_size, heads_num=3, dropout=0.1, pool_strategy='attention'):
        super().__init__()
        self.hidden_size = hidden_size
        self.heads_num = heads_num
        self.head_dim = hidden_size // heads_num  # 每个头的维度
        self.pool_strategy = pool_strategy  # 池化策略：'mean', 'max', 'attention'

        # QKV投影层
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)

        # 输出投影和正则化
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size)

        # 缩放因子
        self.scale = torch.sqrt(torch.tensor(self.head_dim, dtype=torch.float32))

        # 可选：注意力池化权重（若使用attention策略）
        if pool_strategy == 'attention':
            self.pool_attention = nn.Linear(hidden_size, 1)

    def forward(self, x):
        batch_size, seq_length, hidden_size = x.size()

        # 生成 Q、K、V
        Q = self.query(x)  # [batch_size, seq_length, hidden_size]
        K = self.key(x)  # [batch_size, seq_length, hidden_size]
        V = self.value(x)  # [batch_size, seq_length, hidden_size]

        # 重塑为多头形式
        Q = Q.view(batch_size, seq_length, self.heads_num, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_length, self.heads_num, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_length, self.heads_num, self.head_dim).transpose(1, 2)
        # [batch_size, heads_num, seq_length, head_dim]

        # 计算注意力得分
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        # [batch_size, heads_num, seq_length, seq_length]
        weights = torch.softmax(scores, dim=-1)
        weights = self.dropout(weights)

        # 加权求和
        output = torch.matmul(weights, V)
        # [batch_size, heads_num, seq_length, head_dim]

        # 恢复形状
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_length, hidden_size)
        output = self.proj(output)

        # 池化策略
        if self.pool_strategy == 'mean':
            output = torch.mean(output, dim=1)  # [batch_size, hidden_size]
        elif self.pool_strategy == 'max':
            output = torch.max(output, dim=1)[0]  # [batch_size, hidden_size]
        elif self.pool_strategy == 'attention':
            attn_weights = torch.softmax(self.pool_attention(output), dim=1)  # [batch_size, seq_length, 1]
            output = torch.sum(output * attn_weights, dim=1)  # [batch_size, hidden_size]
        else:
            raise ValueError(f"Unsupported pool_strategy: {self.pool_strategy}")

        # 正则化和残差连接
        output = self.layer_norm(output + x[:, 0, :])  # 残差连接CLS位置或首个token

        return output

class Classifier(nn.Module):
    def __init__(self, args, temperature=1.0,heads_num=3):
        super(Classifier, self).__init__()
        self.temperature = temperature
        self.heads_num = heads_num
        # 处理多个 embedding
        if isinstance(args.embedding, list):
            self.embedding = nn.ModuleList()
            for embedding_type in args.embedding:
                if embedding_type in str2embedding:
                    self.embedding.append(
                        str2embedding[embedding_type](args, len(args.tokenizer.vocab))
                    )
                else:
                    raise ValueError(f"Unsupported embedding type: {embedding_type}")
        else:
            # 单个 embedding
            self.embedding = nn.ModuleList([
                str2embedding[args.embedding](args, len(args.tokenizer.vocab))
            ])
        # print("arg.tokenizer.vocab", len(args.tokenizer.vocab))
        # **动态加权向量初始化（优化点 1：初始化方式 + 可学习）**
        self.embedding_weights = nn.Parameter(
            torch.randn(len(self.embedding)), requires_grad=True  # 使初始分布更加随机
        )

        # **新增：使用 Self-Attention 计算权重（优化点 2）**
        self.query_layer = nn.Linear(args.hidden_size, len(self.embedding))

        # 降维层：将拼接后的 embedding 映射回 hidden_size
        self.embedding_projection = nn.Linear(args.hidden_size, args.hidden_size)

        self.encoder = str2encoder[args.encoder](args)
        self.labels_num = args.labels_num
        self.soft_targets = args.soft_targets
        self.soft_alpha = args.soft_alpha

        self.pooling = MultiHeadAttentionPooling(
            args.hidden_size,
            heads_num=self.heads_num,
            dropout=0.1,
            pool_strategy='attention'
        )

        self.dropout = nn.Dropout(p=0.3)

        self.output_layer_1 = nn.Linear(args.hidden_size, args.hidden_size)
        self.output_layer_2 = nn.Linear(args.hidden_size, self.labels_num)
    def forward(self, src, tgt, seg, soft_tgt=None):
        embeddings = [embedding(src, seg) for embedding in self.embedding]
        embeddings = torch.stack(embeddings, dim=-1)

        query_input = self.embedding_projection(embeddings.mean(dim=-1))  # 先映射到 hidden_size
        query = self.query_layer(query_input)  # [batch_size, seq_length, num_embeddings]
        attn_scores = torch.matmul(query, self.embedding_weights.unsqueeze(-1))
        weights = torch.softmax(attn_scores / self.temperature, dim=-1)

        weighted_embedding = torch.sum(embeddings * weights.unsqueeze(-2), dim=-1)
        emb = self.embedding_projection(weighted_embedding)

        output = self.encoder(emb, seg)

        # Pooling
        # output = torch.mean(output, dim=1)  # [B, H]
        # output, _ = torch.max(output, dim=1)  # [B, H] 沿 dim=1 取最大值
        output = self.pooling(output)
        output = self.dropout(output)
        output = torch.relu(self.output_layer_1(output))
        logits = self.output_layer_2(output)
        if tgt is not None:
            loss_fn = FocalLoss(alpha=0.3, gamma=2.5)
            loss = loss_fn(logits, tgt.view(-1))
            return loss, logits
        else:
            return None, logits


def main():
    parser = add_parser()
    args = parser.parse_args()
    args.config_path = os.path.abspath(r"D:\GO\ET-BERT-main\models\bert_base_config.json")
    # Load the hyperparameters from the config file.
    args = load_hyperparam(args)

    set_seed(args.seed)
    # Count the number of labels.
    args.labels_num = count_labels_num(args.train_path)

    # Build tokenizer.
    print(args)
    args.tokenizer = str2tokenizer[args.tokenizer](args)
    # print(args.tokenizer.vocab)

    # Build classification model.
    model = Classifier(args)

    # Load or initialize parameters.
    load_or_initialize_parameters(args, model)
    args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(args.device)
    # Training phase.
    trainset = read_dataset(args, args.train_path)
    print("train_path", args.train_path)
    random.shuffle(trainset)
    instances_num = len(trainset)
    batch_size = args.batch_size
    src = torch.LongTensor([example[0] for example in trainset])
    tgt = torch.LongTensor([example[1] for example in trainset])
    seg = torch.LongTensor([example[2] for example in trainset])
    if args.soft_targets:
        soft_tgt = torch.FloatTensor([example[3] for example in trainset])
    else:
        soft_tgt = None

    args.train_steps = int(instances_num * args.epochs_num / batch_size) + 1

    print("Batch size: ", batch_size)
    print("The number of training instances:", instances_num)
    optimizer, scheduler = build_optimizer(args, model)

    if args.fp16:
        try:
            from apex import amp
        except ImportError:
            raise ImportError("Please install apex from https://www.github.com/nvidia/apex to use fp16 training.")
        model, optimizer = amp.initialize(model, optimizer, opt_level=args.fp16_opt_level)
        args.amp = amp

    if torch.cuda.device_count() > 1:
        print("{} GPUs are available. Let's use them.".format(torch.cuda.device_count()))
        model = torch.nn.DataParallel(model)
    args.model = model
    total_loss, result, best_result = 0.0, 0.0, 0.0
    print("Start training.")
    for epoch in tqdm.tqdm(range(1, args.epochs_num + 1)):
        model.train()
        for i, (src_batch, tgt_batch, seg_batch, soft_tgt_batch) in enumerate(batch_loader(batch_size, src, tgt, seg, soft_tgt)):
            loss = train_model(args, model, optimizer, scheduler, src_batch, tgt_batch, seg_batch, soft_tgt_batch)
            total_loss += loss.item()
            # 记录训练损失到 TensorBoard
            # global_step = epoch * len(trainset) + i  # 总步骤数
            if (i + 1) % args.report_steps == 0:
                print("Epoch id: {}, Training steps: {}, Avg loss: {:.3f}".format(epoch, i + 1, total_loss / args.report_steps))
                total_loss = 0.0
                # writer.add_scalar('Loss/train', loss.item(), i+1)
        # 在每个 epoch 结束后记录验证准确率
        result = evaluate(args, read_dataset(args, args.dev_path))
        # writer.add_scalar('Accuracy/val', result[0], epoch)  # 记录验证集准确率

        if result[0] > best_result:
            best_result = result[0]
            save_model(model, args.output_model_path)
    # writer.close()


def test_evaluate():

    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    finetune_opts(parser)  #Test时，在里面加载需要的模型
    parser.add_argument("--tokenizer", choices=["bert", "char", "space"], default="bert",
                        help="Specify the tokenizer."
                             "Original Google BERT uses bert tokenizer on Chinese corpus."
                             "Char tokenizer segments sentences into characters."
                             "Space tokenizer segments sentences into words according to space."
                        )
    parser.add_argument("--soft_targets", action='store_true',
                        help="Train model with logits.")
    parser.add_argument("--soft_alpha", type=float, default=0.5,
                        help="Weight of the soft targets loss.")

    parser.add_argument("--vocab_path", default=None, type=str,
                        help="Path of the vocabulary file.")
    parser.add_argument("--merges_path", default=None, type=str,
                        help="Path of the merges file.")
    parser.add_argument("--spm_model_path", default=None, type=str,
                        help="Path of the sentence piece model.")
    parser.add_argument("--do_lower_case", choices=["true", "false"], default="true",
                        help="Whether to lower case the input")
    parser.add_argument("--fp16", action="store_true", help="Enable FP16 mixed precision training.")
    parser.add_argument("--fp16_opt_level", type=str, default="O1",
                        help="Optimization level for FP16 training: 'O0', 'O1', 'O2', 'O3'. Default is 'O1'.")

    args = parser.parse_args()

    args.config_path = os.path.abspath(r"D:\GO\ET-BERT-main\models\bert_base_config.json")

    # Load the hyperparameters from the config file.
    args = load_hyperparam(args)

    set_seed(args.seed)

    # Count the number of labels.
    args.labels_num = count_labels_num(args.train_path)


    # Build tokenizer.
    args.tokenizer = str2tokenizer[args.tokenizer](args)
    print('args.tokenizer',args.tokenizer)
    # Build classification model.
    model = Classifier(args)

    # Load or initialize parameters.
    load_or_initialize_parameters(args, model)

    args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(args.device)

    trainset = read_dataset(args, args.train_path)
    random.shuffle(trainset)
    instances_num = len(trainset)
    batch_size = args.batch_size

    args.train_steps = int(instances_num * args.epochs_num / batch_size) + 1
    optimizer, scheduler = build_optimizer(args, model)

    if args.fp16:
        try:
            from apex import amp
        except ImportError:
            raise ImportError("Please install apex from https://www.github.com/nvidia/apex to use fp16 training.")
        model, optimizer = amp.initialize(model, optimizer, opt_level=args.fp16_opt_level)
        args.amp = amp

    args.model = model

    # Evaluation phase.
    if args.test_path is not None:
        print("Test set evaluation.")
        if torch.cuda.device_count() > 1:
            model.module.load_state_dict(torch.load(args.output_model_path))
        else:
            print(args.output_model_path)
            model.load_state_dict(torch.load(args.output_model_path))
        evaluate(args, read_dataset(args, args.test_path), True)


def plot_label_distribution(train_path, args, save_txt_path="USTC_TFC_Distribution_Data.txt"):
    # 读取训练集
    trainset = read_dataset(args, train_path)

    # 获取所有标签
    labels = [example[1] for example in trainset]

    # 统计各类别出现次数
    label_counter = Counter(labels)

    # 将类别按从小到大排序
    sorted_labels = sorted(label_counter.items())
    label_ids = [item[0] for item in sorted_labels]
    counts = [item[1] for item in sorted_labels]

    # 类别对应标签（务必确保顺序一致）
    labels_USTC_TFC = [
        "BitTorrent", "Cridex", "Facetime", "FTP", "Geodo", "Gmail",
        "Htbot", "Miuref", "MySQL", "Neris", "Nsis-ay", "Outlook",
        "Shifu", "Skype", "SMB", "Tinba", "Virut", "Warcraft",
        "Weibo", "Zeus"
    ]
    # labels_Tls = [
    #     "51cto.com", "acm.org", "alicdn.com", "biligame.com", "gitlab.com",
    #     "goat.com", "huawei.com", "leetcode-cn.com", "nike.com", "office.net",
    #     "overleaf.com", "qq.com", "researchgate.net", "smzdm.com", "thepaper.cn",
    #     "twimg.com", "vivo.com.cn", "weibo.com", "wikipedia.org", "xiaomi.com"
    # ]
    # labels_vpn_app = [
    #     "AIM", "Email", "Facebook", "Gmail", "Hangout", "ICQ",
    #     "Netflix", "Scp", "Skype", "Spotify", "Tor", "Torrent",
    #     "Vimeo", "Voipbuster", "Vpn-ftps", "Vpn-sftp", "youtupe"
    # ]
    # labels_vpn_service = [
    #     "Chat", "Email", "Ft", "P2P", "Stream", "Voip",
    #     "Vpn-chat", "Vpn-email", "Vpn-ft", "Vpn-p2p", "Vpn-stream", "Vpn-voip"
    # ]
    # 只保留当前数据中出现的标签名称（label_ids 是 0-based）
    visible_labels = [labels_USTC_TFC[i] for i in label_ids]

    # === 保存数据到 TXT 文件（供 Origin 使用） ===
    with open(save_txt_path, 'w', encoding='utf-8') as f:
        f.write("Label\tCount\n")
        for label, count in zip(visible_labels, counts):
            f.write(f"{label}\t{count}\n")
    print(f"Label distribution data saved to: {os.path.abspath(save_txt_path)}")

    # 设置字体属性（Times New Roman，小四号12pt）
    font = FontProperties(family='Times New Roman', size=12)

    # 绘制横向柱状图
    plt.figure(figsize=(10, 6))
    plt.barh(visible_labels, counts, color='lightsalmon')
    # plt.barh(visible_labels, counts, color='skyblue')
    plt.xlim(left=0)


    ax = plt.gca()
    ax.margins(y=0)
    ax.set_yticks(range(len(visible_labels)))
    ax.set_yticklabels(visible_labels, fontproperties=font)

    plt.subplots_adjust(left=0.18)


    plt.subplots_adjust(left=0.5)
    plt.xlabel('Count', fontproperties=font)
    plt.ylabel('Label', fontproperties=font)
    plt.title('Label Distribution in Training Set', fontproperties=font)
    plt.xticks(fontproperties=font)
    plt.yticks(fontproperties=font)
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("USTC_TFC_Distribution_Horizontal.png", dpi=600, bbox_inches='tight')
    plt.show()


def Grid_Search_FocalLoss():
    parser = add_parser()
    args = parser.parse_args()
    args.config_path = os.path.abspath(r"D:\GO\ET-BERT-main\models\bert_base_config.json")
    args = load_hyperparam(args)
    set_seed(args.seed)
    args.labels_num = count_labels_num(args.train_path)
    args.tokenizer = str2tokenizer[args.tokenizer](args)
    # # 示例调用（放在 main 函数或训练前执行）
    plot_label_distribution(args.train_path, args)
    # alpha_values = [0.1, 0.3, 0.5, 0.7, 0.9]
    # gamma_values = [0.5, 1.0, 1.5, 2.0, 2.5]
    alpha_values = [0.75]
    gamma_values = [1.0, 1.5, 2.0]
    results = np.zeros((len(alpha_values), len(gamma_values)))

    best_alpha, best_gamma, best_result = None, None, 0.0

    for i, alpha in enumerate(alpha_values):
        for j, gamma in enumerate(gamma_values):
            print(f"Testing alpha={alpha}, gamma={gamma}")
            model = Classifier(args)
            load_or_initialize_parameters(args, model)
            args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            model = model.to(args.device)
            args.model = model  # 这行是关键

            trainset = read_dataset(args, args.train_path)
            random.shuffle(trainset)
            batch_size = args.batch_size
            src = torch.LongTensor([example[0] for example in trainset])
            tgt = torch.LongTensor([example[1] for example in trainset])
            seg = torch.LongTensor([example[2] for example in trainset])
            soft_tgt = torch.FloatTensor([example[3] for example in trainset]) if args.soft_targets else None

            args.train_steps = int(len(trainset) * args.epochs_num / args.batch_size) + 1
            optimizer, scheduler = build_optimizer(args, model)

            for epoch in range(1, args.epochs_num + 1):
                model.train()
                for src_batch, tgt_batch, seg_batch, soft_tgt_batch in batch_loader(batch_size, src, tgt, seg,
                                                                                    soft_tgt):
                    args.alpha = alpha
                    args.gamma = gamma
                    loss = train_model(args, model, optimizer, scheduler, src_batch, tgt_batch, seg_batch, soft_tgt_batch)

            result = evaluate(args, read_dataset(args, args.dev_path))
            results[i, j] = result[0]
            print(f"Alpha: {alpha}, Gamma: {gamma}, Validation Score: {result[0]}")

            if result[0] > best_result:
                best_result = result[0]
                best_alpha, best_gamma = alpha, gamma

    print(f"Best Alpha: {best_alpha}, Best Gamma: {best_gamma}, Best Score: {best_result}")

    # 绘制热力图
    plt.figure(figsize=(8, 6))
    plt.imshow(results, cmap='viridis', interpolation='nearest')
    plt.colorbar(label='Validation Score')
    plt.xticks(np.arange(len(gamma_values)), gamma_values)
    plt.yticks(np.arange(len(alpha_values)), alpha_values)
    plt.xlabel('Gamma')
    plt.ylabel('Alpha')
    plt.title('Grid Search Results for Focal Loss')
    plt.show()


def smooth_curve(data, window_size=10):
    """对曲线进行滑动平均平滑处理"""
    if len(data) < window_size:
        return data  # 不足窗口就不平滑
    return [sum(data[i:i + window_size]) / window_size for i in range(len(data) - window_size + 1)]





if __name__ == '__main__':
    # test_evaluate()
    # Grid_Search_FocalLoss()
    main()

