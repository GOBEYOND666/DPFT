"""
This script provides an exmaple to wrap UER-py for classification.
"""
import random
import argparse
import torch
import torch.nn as nn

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
import os
import seaborn as sns
import matplotlib.pyplot as plt
# from torch.utils.tensorboard import SummaryWriter

# writer = SummaryWriter(log_dir="logs/embedding_analysis")
# global_step = 0

def count_labels_num(path):
    labels_set, columns = set(), {}
    with open(path, mode="r", encoding="utf-8") as f:
        for line_id, line in enumerate(f):
            if line_id == 0:
                for i, column_name in enumerate(line.strip().split("\t")):
                    columns[column_name] = i
                continue
            line = line.strip().split("\t")
            label = int(line[columns["label"]])
            labels_set.add(label)
    return len(labels_set)


def load_or_initialize_parameters(args, model):
    if args.pretrained_model_path is not None:
        # Initialize with pretrained model.
        model.load_state_dict(torch.load(args.pretrained_model_path, map_location={'cuda:1':'cuda:0', 'cuda:2':'cuda:0', 'cuda:3':'cuda:0'}), strict=False)
    else:
        # Initialize with normal distribution.
        for n, p in list(model.named_parameters()):
            if "gamma" not in n and "beta" not in n:
                p.data.normal_(0, 0.02)


def build_optimizer(args, model):
    param_optimizer = list(model.named_parameters())
    no_decay = ['bias', 'gamma', 'beta']
    optimizer_grouped_parameters = [
                {'params': [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)], 'weight_decay_rate': 0.01},
                {'params': [p for n, p in param_optimizer if any(nd in n for nd in no_decay)], 'weight_decay_rate': 0.0}
    ]
    if args.optimizer in ["adamw"]:
        optimizer = str2optimizer[args.optimizer](optimizer_grouped_parameters, lr=args.learning_rate, correct_bias=False)
    else:
        optimizer = str2optimizer[args.optimizer](optimizer_grouped_parameters, lr=args.learning_rate,
                                                  scale_parameter=False, relative_step=False)
    if args.scheduler in ["constant"]:
        scheduler = str2scheduler[args.scheduler](optimizer)
    elif args.scheduler in ["constant_with_warmup"]:
        scheduler = str2scheduler[args.scheduler](optimizer, args.train_steps*args.warmup)
    else:
        scheduler = str2scheduler[args.scheduler](optimizer, args.train_steps*args.warmup, args.train_steps)
    return optimizer, scheduler


def batch_loader(batch_size, src, tgt, seg, soft_tgt=None):
    instances_num = src.size()[0]
    for i in range(instances_num // batch_size):
        src_batch = src[i * batch_size : (i + 1) * batch_size, :]
        tgt_batch = tgt[i * batch_size : (i + 1) * batch_size]
        seg_batch = seg[i * batch_size : (i + 1) * batch_size, :]
        if soft_tgt is not None:
            soft_tgt_batch = soft_tgt[i * batch_size : (i + 1) * batch_size, :]
            yield src_batch, tgt_batch, seg_batch, soft_tgt_batch
        else:
            yield src_batch, tgt_batch, seg_batch, None
    if instances_num > instances_num // batch_size * batch_size:
        src_batch = src[instances_num // batch_size * batch_size :, :]
        tgt_batch = tgt[instances_num // batch_size * batch_size :]
        seg_batch = seg[instances_num // batch_size * batch_size :, :]
        if soft_tgt is not None:
            soft_tgt_batch = soft_tgt[instances_num // batch_size * batch_size :, :]
            yield src_batch, tgt_batch, seg_batch, soft_tgt_batch
        else:
            yield src_batch, tgt_batch, seg_batch, None


def read_dataset(args, path):
    dataset, columns = [], {}
    with open(path, mode="r", encoding="utf-8") as f:
        for line_id, line in enumerate(f):
            if line_id == 0: #检查是否是第一行 第一行的内容 label	text_a    columns = { "label": 0, "text_a": 1}
                for i, column_name in enumerate(line.strip().split("\t")):
                    columns[column_name] = i
                continue
            line = line[:-1].split("\t")
            tgt = int(line[columns["label"]])
            if args.soft_targets and "logits" in columns.keys():
                soft_tgt = [float(value) for value in line[columns["logits"]].split(" ")]
            if "text_b" not in columns:  # Sentence classification.
                text_a = line[columns["text_a"]]
                src = args.tokenizer.convert_tokens_to_ids([CLS_TOKEN] + args.tokenizer.tokenize(text_a))
                seg = [1] * len(src)
            else:  # Sentence-pair classification.
                text_a, text_b = line[columns["text_a"]], line[columns["text_b"]]
                src_a = args.tokenizer.convert_tokens_to_ids([CLS_TOKEN] + args.tokenizer.tokenize(text_a) + [SEP_TOKEN])
                src_b = args.tokenizer.convert_tokens_to_ids(args.tokenizer.tokenize(text_b) + [SEP_TOKEN])
                src = src_a + src_b
                seg = [1] * len(src_a) + [2] * len(src_b)

            if len(src) > args.seq_length:
                src = src[: args.seq_length]
                seg = seg[: args.seq_length]
            while len(src) < args.seq_length:
                src.append(0)
                seg.append(0)
            if args.soft_targets and "logits" in columns.keys():
                dataset.append((src, tgt, seg, soft_tgt))
            else:
                dataset.append((src, tgt, seg))
    return dataset


def train_model(args, model, optimizer, scheduler, src_batch, tgt_batch, seg_batch, soft_tgt_batch=None):
    model.zero_grad()

    src_batch = src_batch.to(args.device)
    tgt_batch = tgt_batch.to(args.device)
    seg_batch = seg_batch.to(args.device)
    if soft_tgt_batch is not None:
        soft_tgt_batch = soft_tgt_batch.to(args.device)

    loss, _ = model(src_batch, tgt_batch, seg_batch, soft_tgt_batch)
    if torch.cuda.device_count() > 1:
        loss = torch.mean(loss)

    if args.fp16:
        with args.amp.scale_loss(loss, optimizer) as scaled_loss:
            scaled_loss.backward()
    else:
        loss.backward()

    optimizer.step()
    scheduler.step()

    return loss


def evaluate(args, dataset, print_confusion_matrix=False):
    src = torch.LongTensor([sample[0] for sample in dataset])
    tgt = torch.LongTensor([sample[1] for sample in dataset])
    seg = torch.LongTensor([sample[2] for sample in dataset])

    batch_size = args.batch_size

    correct = 0
    # Confusion matrix.
    confusion = torch.zeros(args.labels_num, args.labels_num, dtype=torch.long)

    # Initialize accumulators for precision, recall, and F1
    total_precision = 0
    total_recall = 0
    total_f1 = 0
    total_samples = 0  # To accumulate the total number of samples for weighted average

    args.model.eval()

    for i, (src_batch, tgt_batch, seg_batch, _) in enumerate(batch_loader(batch_size, src, tgt, seg)):
        src_batch = src_batch.to(args.device)
        tgt_batch = tgt_batch.to(args.device)
        seg_batch = seg_batch.to(args.device)
        with torch.no_grad():
            _, logits = args.model(src_batch, tgt_batch, seg_batch)
        pred = torch.argmax(nn.Softmax(dim=1)(logits), dim=1)
        gold = tgt_batch
        for j in range(pred.size()[0]):
            confusion[pred[j], gold[j]] += 1
        correct += torch.sum(pred == gold).item()

    if print_confusion_matrix:
        print("Confusion matrix:")
        print(confusion)
        cf_array = confusion.numpy()
        with open(r"D:\GO\ET-BERT-main\results\confusion_matrix.txt",'w') as f:
            for cf_a in cf_array:
                f.write(str(cf_a)+'\n')
        # Plot the confusion matrix
        # 设置字体为 Times New Roman
        plt.rcParams['font.family'] = 'Times New Roman'
        plt.figure(figsize=(12, 10))
        sns.set(font_scale=1)
        # step = max(1, args.labels_num // 20)  # Show every nth label to avoid overcrowding
        # step = 1
        # xticks = range(0, args.labels_num, step)
        # yticks = range(0, args.labels_num, step)
        labels_Tls = [
            "51cto.com", "acm.org", "alicdn.com", "biligame.com", "gitlab.com",
            "goat.com", "huawei.com", "leetcode-cn.com", "nike.com", "office.net",
            "overleaf.com", "qq.com", "researchgate.net", "smzdm.com", "thepaper.cn",
            "twimg.com", "vivo.com.cn", "weibo.com", "wikipedia.org", "xiaomi.com"
        ]

        labels_vpn_app = [
            "AIM", "Email", "Facebook", "Gmail", "Hangout", "ICQ",
            "Netflix", "Scp", "Skype", "Spotify", "Tor", "Torrent",
            "Vimeo", "Voipbuster", "Vpn-ftps", "Vpn-sftp", "youtupe"
        ]

        labels_vpn_service = [
            "Chat", "Email", "Ft", "P2P", "Stream", "Voip",
            "Vpn-chat", "Vpn-email", "Vpn-ft", "Vpn-p2p", "Vpn-stream", "Vpn-voip"
        ]
        labels_USTC_TFC = [
            "BitTorrent", "Cridex", "Facetime", "FTP", "Geodo", "Gmail",
            "Htbot", "Miuref", "MySQL", "Neris", "Nsis-ay", "Outlook",
            "Shifu", "Skype", "SMB", "Tinba", "Virut", "Warcraft",
            "Weibo", "Zeus"
        ]
        # sns.heatmap(cf_array, annot=False, fmt='d', cmap="Blues", cbar=True, square=True,
        #             xticklabels=labels_Tls, yticklabels=labels_Tls)
        # sns.heatmap(cf_array, annot=False, fmt='d', cmap="YlGnBu", cbar=True, square=True,
        #             xticklabels=xticks, yticklabels=yticks)
        # sns.heatmap(cf_array, annot=False, fmt='d', cmap="Oranges", cbar=True, square=True,
        #             xticklabels=labels_USTC_TFC, yticklabels=labels_USTC_TFC)
        sns.heatmap(cf_array, annot=False, fmt='d', cmap="Greens", cbar=True, square=True,
                    xticklabels=labels_vpn_app, yticklabels=labels_vpn_app)                  #VPN_app
        # sns.heatmap(cf_array, annot=False, fmt='d', cmap="PuRd", cbar=True, square=True,
        #             xticklabels=labels_vpn_service, yticklabels=labels_vpn_service)     #vpn_service
        # plt.title("Confusion Matrix", fontsize=18)
        plt.xlabel("True Label", fontsize=18)
        plt.ylabel("Predicted Label", fontsize=18)

        # 设置x轴和y轴的标签字体为小四号
        plt.xticks(ticks=range(len(labels_vpn_app)), labels=labels_vpn_app, rotation=45, fontsize=14)
        plt.yticks(ticks=range(len(labels_vpn_app)), labels=labels_vpn_app, fontsize=14)

        plt.tight_layout()

        # 保存图像，分辨率设置为600dpi
        plt.savefig(r"D:\GO\ET-BERT-main\draw_picture\VPN_App_confusion_matrix_1.PNG", dpi=600)
        # 显示图像
        plt.show()

        # Report precision, recall, and f1 for each class and calculate weighted averages
        print("Report precision, recall, and f1:")
        eps = 1e-9
        total_precision_weighted = 0
        total_recall_weighted = 0
        total_f1_weighted = 0
        total_true_labels = 0  # Total number of true samples for weighted averaging

        for i in range(confusion.size()[0]):
            TP = confusion[i, i].item()
            FP = confusion[:, i].sum().item() - TP
            FN = confusion[i, :].sum().item() - TP

            p = TP / (TP + FP + eps)
            r = TP / (TP + FN + eps)
            if (p + r) == 0:
                f1 = 0
            else:
                f1 = 2 * p * r / (p + r)

            # Weighted average contribution
            total_true_labels += confusion[i, :].sum().item()  # Total number of true samples in class i
            total_precision_weighted += p * confusion[i, :].sum().item()
            total_recall_weighted += r * confusion[i, :].sum().item()
            total_f1_weighted += f1 * confusion[i, :].sum().item()

            print(f"Label {i}: Precision: {p:.3f}, Recall: {r:.3f}, F1: {f1:.3f}")

        # Calculate weighted averages
        precision_final = total_precision_weighted / total_true_labels
        recall_final = total_recall_weighted / total_true_labels
        f1_final = total_f1_weighted / total_true_labels

        print(f"Final Precision (Weighted): {precision_final:.4f}")
        print(f"Final Recall (Weighted): {recall_final:.4f}")
        print(f"Final F1 (Weighted): {f1_final:.4f}")

    print("Acc. (Correct/Total): {:.4f} ({}/{}) ".format(correct / len(dataset), correct, len(dataset)))

    return correct / len(dataset), confusion



def add_parser():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    finetune_opts(parser)
    # parser.add_argument("--pooling_strategy", choices=["mean", "max", "first", "last"], default="first",
    #                     help="Pooling type.")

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
    return parser


