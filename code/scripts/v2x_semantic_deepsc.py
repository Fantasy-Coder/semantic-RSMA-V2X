# -*- coding: utf-8 -*-
"""v2x_semantic_deepsc.py —— 基础模块：真正的语义通信编码器（基于 DeepSC）。

目标：用 DeepSC 的 Transformer 语义编码器 + 可变压缩信道编码器，替代
Zhao 模型里的标量速率乘子 ρ。输出 = 真实的 BLEU-压缩比曲线 A(ρ)。

模块结构：
  1. V2X 文本数据集（合成：车辆消息、路况、安全告警）
  2. DeepSC 语义编码器（Transformer，d_model=128）
  3. 可变压缩信道编码器（输出维度 = ceil(k_v · ρ)，k_v=16 为 DeepSC 默认）
  4. 信道（AWGN，SNR 可调）
  5. 语义解码器（Transformer）
  6. 评估：BLEU-1 / 句级准确率 vs (ρ, SNR) 曲线

用法：
  训练:  python scripts/v2x_semantic_deepsc.py --train
  评估:  python scripts/v2x_semantic_deepsc.py --eval --checkpoint results/sem_deepsc/best.pth
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "external", "DeepSC"))

# ======================================================================
# 1. V2X 合成文本数据集
# ======================================================================
V2X_SENTENCES = [
    "vehicle ahead is braking hard",
    "lane change from left to center",
    "traffic light ahead is red",
    "speed limit changed to sixty",
    "pedestrian crossing in progress",
    "road construction ahead merge right",
    "emergency vehicle approaching from behind",
    "slippery road condition warning",
    "vehicle stopped in right lane",
    "curve ahead reduce speed",
    "fog area visibility reduced",
    "intersection clear proceed with caution",
    "vehicle merging from ramp",
    "traffic congestion ahead five kilometers",
    "traffic signal turning green",
    "blind spot vehicle detected",
    "road surface icy drive carefully",
    "school zone children present",
    "heavy rain reduce speed now",
    "obstacle on road ahead",
]

V2X_VARIATIONS = [
    "{base}",
    "attention {base}",
    "warning {base}",
    "caution {base}",
    "alert {base} immediately",
]


def build_v2x_dataset(n_samples=5000, seed=42):
    """生成 V2X 语义通信的合成文本数据集。"""
    rng = random.Random(seed)
    sentences = []
    for _ in range(n_samples):
        base = rng.choice(V2X_SENTENCES)
        tmpl = rng.choice(V2X_VARIATIONS)
        sent = tmpl.format(base=base)
        # 随机添加一些词汇多样性
        words = sent.split()
        if rng.random() < 0.3:
            pos = rng.randint(0, len(words) - 1)
            words[pos] = words[pos]  # keep same, just structure variety
        sentences.append(" ".join(words))
    return sentences


def build_vocab(sentences, max_vocab=500):
    """构建词汇表。"""
    from collections import Counter
    words = Counter()
    for s in sentences:
        words.update(s.lower().split())
    vocab = {"<PAD>": 0, "<START>": 1, "<END>": 2, "<UNK>": 3}
    for w, cnt in words.most_common(max_vocab - 4):
        vocab[w] = len(vocab)
    return vocab


class V2XTextDataset(Dataset):
    def __init__(self, sentences, vocab, max_len=20):
        self.sentences = sentences
        self.vocab = vocab
        self.max_len = max_len
        self.idx_sentences = [self._encode(s) for s in sentences]

    def _encode(self, sent):
        idxs = [self.vocab["<START>"]]
        for w in sent.lower().split():
            idxs.append(self.vocab.get(w, self.vocab["<UNK>"]))
        idxs.append(self.vocab["<END>"])
        idxs = idxs[:self.max_len]
        while len(idxs) < self.max_len:
            idxs.append(self.vocab["<PAD>"])
        return idxs

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        return torch.tensor(self.idx_sentences[idx], dtype=torch.long)


# ======================================================================
# 2. DeepSC 模型（简化版，适配 V2X 数据）
# ======================================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=500):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.dense = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        B = q.size(0)
        q = self.wq(q).view(B, -1, self.n_heads, self.d_k).transpose(1, 2)
        k = self.wk(k).view(B, -1, self.n_heads, self.d_k).transpose(1, 2)
        v = self.wv(v).view(B, -1, self.n_heads, self.d_k).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            m = mask.unsqueeze(1)
            if m.dtype != torch.bool:
                m = m.bool()
            scores = scores.masked_fill(m, -1e9)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, -1, self.n_heads * self.d_k)
        return self.dropout(self.dense(out))


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.mha = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        x = self.ln1(x + self.mha(x, x, x, mask))
        x = self.ln2(x + self.ffn(x))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_mha = MultiHeadAttention(d_model, n_heads, dropout)
        self.src_mha = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ln3 = nn.LayerNorm(d_model)

    def forward(self, x, memory, self_mask=None, src_mask=None):
        x = self.ln1(x + self.self_mha(x, x, x, self_mask))
        x = self.ln2(x + self.src_mha(x, memory, memory, src_mask))
        x = self.ln3(x + self.ffn(x))
        return x


class SemanticEncoder(nn.Module):
    """DeepSC 语义编码器（Transformer）。"""
    def __init__(self, vocab_size, d_model=128, n_layers=3, n_heads=4, d_ff=256, max_len=20):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = PositionalEncoding(d_model)
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff) for _ in range(n_layers)
        ])

    def forward(self, x, mask=None):
        x = self.embed(x) * math.sqrt(self.d_model)
        x = self.pos(x)
        for layer in self.layers:
            x = layer(x, mask)
        return x


class SemanticDecoder(nn.Module):
    """DeepSC 语义解码器（Transformer）。"""
    def __init__(self, vocab_size, d_model=128, n_layers=3, n_heads=4, d_ff=256, max_len=20):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = PositionalEncoding(d_model)
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_ff) for _ in range(n_layers)
        ])
        self.out = nn.Linear(d_model, vocab_size)

    def forward(self, x, memory, self_mask=None, src_mask=None):
        x = self.embed(x) * math.sqrt(self.d_model)
        x = self.pos(x)
        for layer in self.layers:
            x = layer(x, memory, self_mask, src_mask)
        return self.out(x)


class VariableChannelCodec(nn.Module):
    """可变压缩信道编码器/解码器。

    压缩比 ρ ∈ (0, 1]：控制信道编码器的输出维度。
    output_dim = max(2, ceil(k_v · ρ))，k_v = 基准维度（DeepSC 默认 16）。

    ρ = 1.0   → output_dim = k_v = 16（不压缩）
    ρ = 0.5   → output_dim = 8（2 倍压缩）
    ρ = 0.25  → output_dim = 4（4 倍压缩）
    ρ = 0.125 → output_dim = 2（8 倍压缩）
    """
    def __init__(self, d_model=128, k_v=16):
        super().__init__()
        self.d_model = d_model
        self.k_v = k_v

    def encode_dim(self, rho):
        return max(2, math.ceil(self.k_v * rho))

    def build_encoder(self, rho):
        dim_out = self.encode_dim(rho)
        return nn.Sequential(
            nn.Linear(self.d_model, 64),
            nn.ReLU(),
            nn.Linear(64, dim_out),
        )

    def build_decoder(self, rho):
        dim_in = self.encode_dim(rho)
        return nn.Sequential(
            nn.Linear(dim_in, 64),
            nn.ReLU(),
            nn.Linear(64, self.d_model),
        )


class DeepSCVariable(nn.Module):
    """DeepSC + 可变压缩比。训练时对多个 ρ 值联合训练（共享 Transformer，
    不同的信道编解码器头）。"""
    def __init__(self, vocab_size, d_model=128, k_v=16,
                 rho_list=(1.0, 0.75, 0.5, 0.25, 0.125),
                 n_layers=3, n_heads=4, d_ff=256, max_len=20):
        super().__init__()
        self.d_model = d_model
        self.k_v = k_v
        self.rho_list = list(rho_list)
        self.max_len = max_len

        # 共享的语义编码器和解码器（Transformer）
        self.encoder = SemanticEncoder(vocab_size, d_model, n_layers, n_heads, d_ff, max_len)
        self.decoder = SemanticDecoder(vocab_size, d_model, n_layers, n_heads, d_ff, max_len)

        # 每个 ρ 对应一对信道编解码器（key 不能含小数点）
        self.channel_encoders = nn.ModuleDict()
        self.channel_decoders = nn.ModuleDict()
        for rho in self.rho_list:
            key = f"rho_{str(rho).replace('.', '_')}"
            self.channel_encoders[key] = VariableChannelCodec(d_model, k_v).build_encoder(rho)
            self.channel_decoders[key] = VariableChannelCodec(d_model, k_v).build_decoder(rho)

    def forward(self, src, trg_inp, rho, snr_db, pad_idx):
        """前向：编码 → 信道（AWGN）→ 解码。"""
        key = f"rho_{str(rho).replace('.', '_')}"
        if key not in self.channel_encoders:
            # 插值模式：选最近的 ρ
            closest = min(self.rho_list, key=lambda r: abs(r - rho))
            key = f"rho_{str(closest).replace('.', '_')}"

        src_mask = (src == pad_idx).unsqueeze(-2).float()
        trg_mask = (trg_inp == pad_idx).unsqueeze(-2).float()

        # 下三角掩码
        seq_len = trg_inp.size(1)
        subsequent = np.triu(np.ones((1, seq_len, seq_len)), k=1).astype("uint8")
        look_ahead = torch.from_numpy(subsequent).float()
        combined = torch.max(trg_mask, look_ahead)

        # 语义编码
        enc_out = self.encoder(src, src_mask)
        # 信道编码（压缩）
        channel_enc = self.channel_encoders[key](enc_out)
        # 功率归一化
        power = torch.mean(channel_enc ** 2).sqrt()
        if power > 1:
            channel_enc = channel_enc / power
        # AWGN 信道
        snr = 10 ** (snr_db / 10)
        noise_std = 1 / math.sqrt(2 * snr)
        rx_sig = channel_enc + torch.randn_like(channel_enc) * noise_std
        # 信道解码
        channel_dec = self.channel_decoders[key](rx_sig)
        # 语义解码
        dec_out = self.decoder(trg_inp, channel_dec, combined, src_mask)
        return dec_out


# ======================================================================
# 3. 训练与评估
# ======================================================================
def train(model, train_loader, vocab, device, epochs=30, lr=1e-4):
    pad_idx = vocab["<PAD>"]
    start_idx = vocab["<START>"]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss(reduction="none")
    model.train()

    rho_list = model.rho_list
    snr_range = (2, 12)  # dB

    for epoch in range(epochs):
        total_loss = 0
        n_batches = 0
        for batch in train_loader:
            batch = batch.to(device)
            trg_inp = batch[:, :-1]
            trg_real = batch[:, 1:]

            rho = random.choice(rho_list)
            snr = random.uniform(*snr_range)

            optimizer.zero_grad()
            pred = model(batch, trg_inp, rho, snr, pad_idx)

            ntokens = pred.size(-1)
            loss_mat = criterion(pred.contiguous().view(-1, ntokens),
                                 trg_real.contiguous().view(-1))
            mask = (trg_real != pad_idx).float().view(-1)
            loss = (loss_mat * mask).mean()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg = total_loss / max(n_batches, 1)
        if (epoch + 1) % 5 == 0:
            print(f"  epoch {epoch+1}/{epochs}: loss={avg:.4f}", flush=True)

    return model


def evaluate_bleu(model, test_loader, vocab, device, rho_list, snr_list):
    """评估不同 (ρ, SNR) 组合下的词级准确率（BLEU-1 简化版，不依赖 nltk）。"""
    pad_idx = vocab["<PAD>"]
    start_idx = vocab["<START>"]
    end_idx = vocab["<END>"]
    idx_to_word = {v: k for k, v in vocab.items()}
    model.eval()

    def word_accuracy(ref_words, hyp_words):
        """简化 BLEU-1：匹配的一元词比例。"""
        if not ref_words or not hyp_words:
            return 0.0
        from collections import Counter
        ref_cnt = Counter(ref_words)
        hyp_cnt = Counter(hyp_words)
        match = sum((ref_cnt & hyp_cnt).values())
        return match / max(len(ref_words), 1)

    results = {}
    with torch.no_grad():
        for rho in rho_list:
            for snr in snr_list:
                accs = []
                for batch in test_loader:
                    batch = batch.to(device)
                    trg_inp = batch[:, :-1]
                    pred = model(batch, trg_inp, rho, snr, pad_idx)
                    pred_words = pred.argmax(dim=-1)

                    for i in range(batch.size(0)):
                        ref = []
                        for idx in batch[i].cpu().numpy():
                            w = idx_to_word.get(idx, "")
                            if w in ("<PAD>", "<END>"):
                                break
                            if w not in ("<START>",):
                                ref.append(w)
                        hyp = []
                        for idx in pred_words[i].cpu().numpy():
                            w = idx_to_word.get(idx, "")
                            if w in ("<PAD>", "<END>"):
                                break
                            if w not in ("<START>",):
                                hyp.append(w)
                        if len(ref) > 0:
                            accs.append(word_accuracy(ref, hyp))

                key = f"rho={rho:.3f}_snr={snr:.0f}dB"
                results[key] = float(np.mean(accs)) if accs else 0.0
                print(f"  {key}: acc = {results[key]:.4f}", flush=True)

    return results


# ======================================================================
# 主程序
# ======================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--checkpoint", default=os.path.join(CODE, "results", "sem_deepsc", "best.pth"))
    ap.add_argument("--n-samples", type=int, default=3000)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--k-v", type=int, default=16, help="基准信道编码维度")
    ap.add_argument("--rho-list", default="1.0,0.75,0.5,0.25,0.125")
    args = ap.parse_args()

    device = torch.device("cpu")
    rho_list = [float(x) for x in args.rho_list.split(",")]

    # 数据
    sentences = build_v2x_dataset(args.n_samples)
    vocab = build_vocab(sentences)
    n_train = int(0.8 * len(sentences))
    train_sents = sentences[:n_train]
    test_sents = sentences[n_train:]

    train_ds = V2XTextDataset(train_sents, vocab)
    test_ds = V2XTextDataset(test_sents, vocab)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    print(f"[sem] vocab={len(vocab)}, train={len(train_ds)}, test={len(test_ds)}")
    print(f"[sem] rho_list={rho_list}, k_v={args.k_v}, d_model={args.d_model}")

    # 模型
    model = DeepSCVariable(
        vocab_size=len(vocab), d_model=args.d_model, k_v=args.k_v,
        rho_list=rho_list, n_layers=2, n_heads=2, d_ff=128, max_len=20
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[sem] model params: {n_params:,}")

    if args.train:
        print("[sem] training...")
        t0 = time.time()
        model = train(model, train_loader, vocab, device, epochs=args.epochs)
        print(f"[sem] training done in {time.time()-t0:.1f}s")
        os.makedirs(os.path.dirname(args.checkpoint), exist_ok=True)
        torch.save(model.state_dict(), args.checkpoint)
        print(f"[sem] saved → {args.checkpoint}")
        args.eval = True

    if args.eval:
        if not args.train:
            model.load_state_dict(torch.load(args.checkpoint, map_location=device))
            print(f"[sem] loaded ← {args.checkpoint}")
        print("[sem] evaluating BLEU vs (rho, SNR)...")
        snr_list = [0, 5, 10, 15, 20]
        results = evaluate_bleu(model, test_loader, vocab, device, rho_list, snr_list)

        # 保存结果
        out_dir = os.path.dirname(args.checkpoint)
        with open(os.path.join(out_dir, "bleu_vs_rho_snr.json"), "w") as f:
            json.dump(results, f, indent=2)
        print(f"[sem] results → {os.path.join(out_dir, 'bleu_vs_rho_snr.json')}")

        # 打印矩阵
        print("\n=== BLEU-1 矩阵 ===")
        print(f"{'ρ':>6}", end="")
        for snr in snr_list:
            print(f"  {snr:>4}dB", end="")
        print()
        for rho in rho_list:
            print(f"{rho:>6.3f}", end="")
            for snr in snr_list:
                key = f"rho={rho:.3f}_snr={snr:.0f}dB"
                print(f"  {results.get(key, 0):.4f}", end="")
            print()


if __name__ == "__main__":
    main()
