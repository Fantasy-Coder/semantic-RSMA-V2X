# -*- coding: utf-8 -*-
"""v2x_semantic_deepsc.py —— 基础模块：真正的语义通信编码器（基于 DeepSC）。

目标：用 DeepSC 的 Transformer 语义编码器 + 可变压缩信道编码器，替代
Zhao 模型里的标量速率乘子 ρ。输出 = 真实的 BLEU-压缩比曲线 A(ρ)。

模块结构：
  1. V2X 文本数据集（真实语料：Europarl / Project Gutenberg；无则回退复杂合成）
  2. DeepSC 语义编码器（Transformer，d_model=128）
  3. 可变压缩信道编码器（输出维度 = ceil(k_v · ρ)，k_v=16 为 DeepSC 默认）
  4. 信道（AWGN，SNR 可调）
  5. 语义解码器（Transformer）
  6. 评估：BLEU-1 / 句级准确率 vs (ρ, SNR) 曲线

用法：
  训练:  python scripts/v2x_semantic_deepsc.py --train
  评估:  python scripts/v2x_semantic_deepsc.py --eval --checkpoint results/sem_deepsc/best.pth

数据（优先级从高到低）：
  1. code/data/europarl-v7.de-en.en（或从 europarl_de-en.tgz 自动解压）
  2. code/data/gutenberg_*.txt（Project Gutenberg 书籍纯文本）
  清洗（小写、去标点、6~18 词、去重）后缓存为 data/v2x_real_sentences.txt
  3. 回退：复杂合成 V2X 生成器（数百句式组合，>500 词汇量）

输出：
  results/sem_deepsc/greedy_bleu1.json —— (rho, SNR) → 词级准确率矩阵
  results/sem_deepsc/greedy_curve.json  —— A(ρ) 实测点 + power-law / logistic 拟合
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import re
import shutil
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
# 1. 真实文本语料（Europarl / Gutenberg）+ 复杂合成回退
# ======================================================================
DATA_DIR = os.path.join(CODE, "data")
CACHE_FILE = os.path.join(DATA_DIR, "v2x_real_sentences.txt")
EUROPARL_TGZ = os.path.join(DATA_DIR, "europarl_de-en.tgz")
EUROPARL_EN = os.path.join(DATA_DIR, "europarl-v7.de-en.en")


def _clean_sentence(raw, min_words=6, max_words=18):
    """清洗一句话：小写、只保留 [a-z0-9 ]，按词数过滤。返回 None 表示丢弃。"""
    s = re.sub(r"[^a-z0-9]+", " ", raw.lower()).strip()
    words = s.split()
    if not (min_words <= len(words) <= max_words):
        return None
    if len(set(words)) < 0.5 * len(words):  # 排版噪声：大量重复词
        return None
    return " ".join(words)


def _sentences_from_gutenberg(path):
    """Project Gutenberg 纯文本 → 句子列表（去掉头尾许可证与项目标记）。"""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    i = text.find("*** START OF")
    j = text.find("*** END OF")
    if i >= 0:
        text = text[i:]
    if j >= 0:
        text = text[:j]
    text = text.replace("\r", " ").replace("\n", " ")
    text = re.sub(r"_+", " ", text)  # 去掉 __斜体__ 标记
    out = []
    for frag in re.split(r"[.!?:;]+", text):
        c = _clean_sentence(frag)
        if c:
            out.append(c)
    return out


def _sentences_from_europarl(path, max_lines=200000):
    """Europarl 平行语料英文侧（每行一句）→ 清洗后的句子列表。"""
    out = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for k, line in enumerate(f):
            if k >= max_lines:
                break
            c = _clean_sentence(line)
            if c:
                out.append(c)
    return out


def _extract_europarl_en(tgz_path, dest_path):
    """从 tgz 中只解压英文侧文件。"""
    import tarfile
    with tarfile.open(tgz_path, "r:gz") as tf:
        member = next(m for m in tf.getmembers()
                      if m.name.endswith("de-en.en"))
        with tf.extractfile(member) as src, open(dest_path, "wb") as dst:
            shutil.copyfileobj(src, dst)
    return dest_path


def prepare_real_corpus(max_cache=80000, seed=42):
    """扫描 data/ 下的原始语料，清洗去重后写入缓存文件。返回句子列表（无源则 None）。"""
    sources = []
    if os.path.exists(EUROPARL_EN):
        sources.append(("europarl-en", _sentences_from_europarl(EUROPARL_EN)))
    elif os.path.exists(EUROPARL_TGZ):
        try:
            print("[data] extracting europarl english side from tgz ...")
            _extract_europarl_en(EUROPARL_TGZ, EUROPARL_EN)
            sources.append(("europarl-en", _sentences_from_europarl(EUROPARL_EN)))
        except Exception as e:  # noqa: BLE001
            print(f"[data] europarl extract failed: {e}")
    for path in sorted(glob.glob(os.path.join(DATA_DIR, "gutenberg_*.txt"))):
        sources.append((os.path.basename(path), _sentences_from_gutenberg(path)))
    if not sources:
        return None
    merged, seen = [], set()
    for name, sents in sources:
        before = len(merged)
        for s in sents:
            if s not in seen:
                seen.add(s)
                merged.append(s)
        print(f"[data] source {name}: {len(sents)} cleaned -> cumulative unique {len(merged)} (+{len(merged)-before})")
    rng = random.Random(seed)
    rng.shuffle(merged)
    merged = merged[:max_cache]
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        for s in merged:
            f.write(s + "\n")
    print(f"[data] real corpus cache -> {CACHE_FILE} ({len(merged)} unique sentences)")
    return merged


# ---- 复杂合成回退（仅当没有任何真实语料时使用）------------------------
V2X_TEMPLATES = [
    "vehicle {num} in {lane} lane is {action} at {speed} km/h",
    "traffic signal at {intersection} is {color} for {direction} traffic",
    "{weather} condition detected on {road_type} ahead {distance} meters",
    "emergency {vehicle_type} approaching from {direction} at {speed} km/h",
    "platooning group of {count} trucks reports {delay} delay near {location}",
    "lane closure on {road_type} requires merge into {lane} lane",
    "vulnerable {roaduser} detected within {distance} meters of {intersection}",
    "hazard {hazard_type} reported by vehicle {num} near {location}",
    "{roaduser} crossing at {intersection} while signal is {color}",
    "connected vehicle {num} broadcasts {delay} arrival estimate for {location}",
    "roadwork zone begins {distance} meters ahead with speed limit {speed} km/h",
    "trailer {vehicle_type} turning {direction} at {intersection} with caution",
    "adaptive cruise failed for vehicle {num} in {weather} near {location}",
    "{hazard_type} on {road_type} reduces visibility to {distance} meters",
    "bus at stop near {location} signals {direction} merge request",
    "toll plaza queue length {count} vehicles with {delay} wait at {location}",
    "collision risk between vehicle {num} and {roaduser} at {intersection}",
    "traffic jam extends {distance} meters on {road_type} toward {location}",
    "sensor reports {weather} and {hazard_type} near {intersection}",
    "vehicle {num} requests {lane} lane priority for {distance} meters",
]

V2X_SLOT_VALUES = {
    "num": [str(i) for i in range(1, 900)],
    "lane": ["left", "center", "right", "inner", "outer", "fast", "slow", "emergency"],
    "action": ["braking", "accelerating", "coasting", "swerving", "stopping", "overtaking"],
    "speed": ["20", "30", "40", "45", "50", "55", "60", "70", "80", "90", "100", "120"],
    "intersection": ["main street", "river bridge", "station square", "market crossing",
                     "tunnel entrance", "highway ramp", "school corner", "park gate"],
    "color": ["red", "amber", "green", "flashing red", "dark"],
    "direction": ["northbound", "southbound", "eastbound", "westbound", "oncoming", "left", "right"],
    "weather": ["heavy rain", "dense fog", "light snow", "strong wind", "hail", "drizzle"],
    "road_type": ["highway", "urban road", "bridge", "tunnel", "mountain pass", "coastal road"],
    "distance": ["50", "80", "100", "150", "200", "300", "400", "500", "800"],
    "vehicle_type": ["ambulance", "fire truck", "police car", "tow truck", "bus", "truck"],
    "count": [str(i) for i in range(2, 40)],
    "delay": ["two minute", "five minute", "ten minute", "fifteen minute", "heavy", "slight"],
    "location": ["downtown depot", "north gate", "river port", "central station",
                 "airport road", "university campus", "industrial park", "old town square"],
    "roaduser": ["pedestrian", "cyclist", "motorcyclist", "child", "worker", "elderly walker"],
    "hazard_type": ["oil spill", "fallen tree", "broken glass", "black ice", "rockslide", "flooding"],
}


def build_v2x_synthetic(n_samples=5000, seed=42):
    """复杂合成 V2X 生成器：模板 × 槽位组合，句子几乎不可能重复。"""
    rng = random.Random(seed)
    out = []
    for _ in range(n_samples):
        tmpl = rng.choice(V2X_TEMPLATES)
        vals = {k: rng.choice(v) for k, v in V2X_SLOT_VALUES.items()}
        out.append(tmpl.format(**vals))
    return out


def build_v2x_dataset(n_samples=5000, seed=42, clip_vocab=800):
    """加载真实语料（缓存或 data/ 原始文件）；无真实数据则回退复杂合成生成器。

    clip_vocab > 0 时：统计整个语料词频，只保留由最高频 clip_vocab 个词组成的
    句子（UNK≈0）。这样词汇量仍是真实文本量级（数百），但小模型在 CPU 训练
    预算内能真正学会利用信道特征做句子重建，而不是退化成上下文语言模型。
    """
    sents = None
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            sents = [ln.strip() for ln in f if ln.strip()]
        print(f"[data] loaded real corpus cache: {len(sents)} sentences")
    else:
        sents = prepare_real_corpus(seed=seed)
    if not sents:
        print("[data] no real corpus available -> rich synthetic V2X generator")
        return build_v2x_synthetic(n_samples, seed)
    if clip_vocab and clip_vocab > 0:
        from collections import Counter
        cnt = Counter(w for s in sents for w in s.split())
        top = set(w for w, _ in cnt.most_common(clip_vocab))
        before = len(sents)
        sents = [s for s in sents if all(w in top for w in s.split())]
        print(f"[data] vocab-clipped corpus (top-{clip_vocab} words): "
              f"{before} -> {len(sents)} sentences")
    rng = random.Random(seed)
    rng.shuffle(sents)
    if len(sents) < n_samples:
        print(f"[data] corpus smaller than requested ({len(sents)} < {n_samples}); using all")
        return sents
    return sents[:n_samples]


def build_vocab(sentences, max_vocab=800):
    """构建词汇表。"""
    from collections import Counter
    words = Counter()
    for s in sentences:
        words.update(s.lower().split())
    vocab = {"<PAD>": 0, "<START>": 1, "<END>": 2, "<UNK>": 3, "<MASK>": 4}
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

    def receive(self, src, rho, snr_db, pad_idx):
        """前向：编码 → 信道（AWGN）→ 解码。"""
        key = f"rho_{str(rho).replace('.', '_')}"
        if key not in self.channel_encoders:
            # 插值模式：选最近的 ρ
            closest = min(self.rho_list, key=lambda r: abs(r - rho))
            key = f"rho_{str(closest).replace('.', '_')}"

        src_mask = (src == pad_idx).unsqueeze(-2).float()
        enc_out = self.encoder(src, src_mask)
        # 信道编码（压缩）
        channel_enc = self.channel_encoders[key](enc_out)
        # 功率归一化：每样本归一到单位平均功率（无论大小都要归一，
        # 否则训练初期小信号会被噪声淹没，解码器会学会忽略信道）
        power = channel_enc.pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
        channel_enc = channel_enc / (power + 1e-8)
        # AWGN 信道
        snr = 10 ** (snr_db / 10)
        # Real-valued coordinates, normalized to unit mean square per coordinate.
        noise_std = 1 / math.sqrt(snr)
        rx_sig = channel_enc + torch.randn_like(channel_enc) * noise_std
        # 信道解码
        channel_dec = self.channel_decoders[key](rx_sig)
        # 语义解码
        return channel_dec, src_mask

    def decode(self, tokens, memory, src_mask, pad_idx):
        n = tokens.size(1)
        causal = torch.ones(n, n, device=tokens.device).triu(1)
        mask = torch.maximum((tokens == pad_idx).unsqueeze(1).float(), causal)
        return self.decoder(tokens, memory, mask, src_mask)

    def forward(self, src, trg_inp, rho, snr_db, pad_idx):
        memory, mask = self.receive(src, rho, snr_db, pad_idx)
        return self.decode(trg_inp, memory, mask, pad_idx)

    @torch.no_grad()
    def greedy(self, src, rho, snr_db, vocab):
        pad = vocab["<PAD>"]
        memory, mask = self.receive(src, rho, snr_db, pad)
        prefix = src.new_full((len(src), 1), vocab["<START>"])
        done = torch.zeros(len(src), dtype=torch.bool, device=src.device)
        for _ in range(self.max_len - 1):
            logits = self.decode(prefix, memory, mask, pad)[:, -1]
            token = logits.argmax(-1).masked_fill(done, pad)
            prefix = torch.cat((prefix, token[:, None]), dim=1)
            done |= (token == vocab["<END>"]) | (token == pad)
            if done.all():
                break
        return prefix[:, 1:]


# ======================================================================
# 3. 训练与评估
# ======================================================================
def train(model, train_loader, vocab, device, epochs=30, lr=3e-4, prefix_dropout=0.35,
          start_epoch=0, save_every=0, checkpoint=None, optimizer_state=None):
    pad_idx = vocab["<PAD>"]
    start_idx = vocab["<START>"]
    mask_idx = vocab.get("<MASK>", vocab["<UNK>"])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
    criterion = nn.CrossEntropyLoss(reduction="none")
    model.train()

    rho_list = model.rho_list
    snr_range = (0, 12)  # dB
    curriculum_epochs = max(1, epochs // 4)  # 前期固定干净信道：先让解码器学会利用信道特征

    for epoch in range(start_epoch, epochs):
        total_loss = 0
        n_batches = 0
        for batch in train_loader:
            batch = batch.to(device)
            trg_inp = batch[:, :-1]
            trg_real = batch[:, 1:]

            # 前缀 dropout：随机遮住解码器输入前缀的一部分词。
            # 被遮住的词无法从局部上下文推断，只能靠信道记忆重建，
            # 这迫使语义/信道编解码器真正协同传信息（否则模型会退化为
            # 纯上下文语言模型，A(ρ) 曲线持平）。评估时用干净前缀。
            if prefix_dropout > 0:
                corrupt = ((torch.rand(trg_inp.shape) < prefix_dropout)
                           & (trg_inp != pad_idx) & (trg_inp != start_idx))
                trg_inp = trg_inp.masked_fill(corrupt, mask_idx)

            rho = random.choice(rho_list)
            if epoch < curriculum_epochs:
                snr = 12.0
            else:
                snr = random.uniform(*snr_range)

            optimizer.zero_grad()
            pred = model(batch, trg_inp, rho, snr, pad_idx)

            ntokens = pred.size(-1)
            loss_mat = criterion(pred.contiguous().view(-1, ntokens),
                                 trg_real.contiguous().view(-1))
            mask = (trg_real != pad_idx).float().view(-1)
            loss = (loss_mat * mask).sum() / mask.sum().clamp(min=1.0)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg = total_loss / max(n_batches, 1)
        if (epoch + 1) % 5 == 0:
            print(f"  epoch {epoch+1}/{epochs}: loss={avg:.4f}", flush=True)
        if save_every and checkpoint and ((epoch + 1) % save_every == 0 or epoch + 1 == epochs):
            tmp = checkpoint + ".tmp"
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "epoch": epoch + 1}, tmp)
            os.replace(tmp, checkpoint)
            print(f"  [ckpt] saved {checkpoint} at epoch {epoch+1}", flush=True)

    return model


def evaluate_bleu(model, test_loader, vocab, device, rho_list, snr_list):
    """评估不同 (ρ, SNR) 组合下的词级准确率（句级 BLEU-1，不依赖 nltk）。"""
    pad_idx = vocab["<PAD>"]
    start_idx = vocab["<START>"]
    end_idx = vocab["<END>"]
    idx_to_word = {v: k for k, v in vocab.items()}
    model.eval()

    def word_accuracy(ref_words, hyp_words):
        """BLEU-1：裁剪精确率乘以长度惩罚。"""
        if not ref_words or not hyp_words:
            return 0.0
        from collections import Counter
        ref_cnt = Counter(ref_words)
        hyp_cnt = Counter(hyp_words)
        match = sum((ref_cnt & hyp_cnt).values())
        return match / len(hyp_words) * math.exp(min(0, 1 - len(ref_words) / len(hyp_words)))

    results = {}
    with torch.no_grad():
        for rho in rho_list:
            for snr in snr_list:
                accs = []
                for batch in test_loader:
                    batch = batch.to(device)
                    pred_words = model.greedy(batch, rho, snr, vocab)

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
# 4. A(ρ) 曲线拟合（供 RSMA 框架使用）
# ======================================================================
def fit_accuracy_curve(results, rho_list, snr_list, out_path):
    """把 A(ρ)（各 SNR 平均的词级准确率）拟合成解析形式。

    两种候选形式：
      power_law: A(ρ) = α₁·ρ^α₂ + α₃
      logistic : A(ρ) = 1/(1+exp(-β₁(ρ-β₂)))
    输出 greedy_curve.json，含实测点、两种拟合参数与 R²。
    """
    from scipy.optimize import curve_fit

    rho_arr, acc_arr = [], []
    per_rho = {}
    for rho in rho_list:
        vals = [results[f"rho={rho:.3f}_snr={snr:.0f}dB"] for snr in snr_list]
        mean_v = float(np.mean(vals))
        per_rho[f"{rho:.3f}"] = {
            "mean_over_snr": mean_v,
            "per_snr_dB": {str(snr): v for snr, v in zip(snr_list, vals)},
        }
        rho_arr.append(rho)
        acc_arr.append(mean_v)
    x = np.array(rho_arr)
    y = np.array(acc_arr)

    def power_law(r, a1, a2, a3):
        return a1 * np.power(r, a2) + a3

    def logistic(r, b1, b2):
        return 1.0 / (1.0 + np.exp(-b1 * (r - b2)))

    ss_tot = float(((y - y.mean()) ** 2).sum())

    def score(yhat):
        ss_res = float(((y - yhat) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
        rmse = float(np.sqrt(np.mean((y - yhat) ** 2)))
        return r2, rmse

    fits = {}
    # --- power law ---
    try:
        span = max(float(y.max() - y.min()), 1e-6)
        p0 = [span, 1.0, float(y.min())]
        # 约束：α₁>0（压缩↑准确率↓）、α₂≥0.05（曲线对 ρ 有真实敏感度，
        # 防止退化为 α₂≈0 的"压缩免费"解）、α₃∈[0,1]（ρ→0 的精度下限）
        popt, _ = curve_fit(power_law, x, y, p0=p0, maxfev=50000,
                            bounds=([0.0, 0.05, 0.0], [1.0, 10.0, 1.0]))
        r2, rmse = score(power_law(x, *popt))
        fits["power_law"] = {
            "form": "A(rho) = alpha1 * rho**alpha2 + alpha3",
            "alpha1": float(popt[0]), "alpha2": float(popt[1]), "alpha3": float(popt[2]),
            "r2": r2, "rmse": rmse,
        }
    except Exception as e:  # noqa: BLE001
        fits["power_law"] = {"error": str(e)}
    # --- logistic（多组初值取最优）---
    try:
        best = None
        for b1_0 in (2.0, 5.0, 10.0):
            for b2_0 in (0.25, 0.5, 0.75):
                try:
                    popt, _ = curve_fit(logistic, x, y, p0=[b1_0, b2_0], maxfev=50000)
                    r2, rmse = score(logistic(x, *popt))
                    if best is None or rmse < best[2]:
                        best = (popt, r2, rmse)
                except Exception:  # noqa: BLE001
                    continue
        if best is None:
            raise RuntimeError("logistic fit did not converge from any initial guess")
        popt, r2, rmse = best
        fits["logistic"] = {
            "form": "A(rho) = 1 / (1 + exp(-beta1 * (rho - beta2)))",
            "beta1": float(popt[0]), "beta2": float(popt[1]),
            "r2": r2, "rmse": rmse,
        }
    except Exception as e:  # noqa: BLE001
        fits["logistic"] = {"error": str(e)}

    candidates = {k: v for k, v in fits.items() if "r2" in v}
    recommended = max(candidates, key=lambda k: candidates[k]["r2"]) if candidates else None

    # 用推荐形式在细网格上取值，供 RSMA 框架直接查表/插值
    grid_rho = [round(0.05 * i, 2) for i in range(1, 21)]
    grid_A = []
    if recommended == "power_law":
        f_ = fits["power_law"]
        grid_A = [float(power_law(r, f_["alpha1"], f_["alpha2"], f_["alpha3"])) for r in grid_rho]
    elif recommended == "logistic":
        f_ = fits["logistic"]
        grid_A = [float(logistic(r, f_["beta1"], f_["beta2"])) for r in grid_rho]

    out = {
        "description": "DeepSC variable-compression semantic accuracy curve A(rho)",
        "metric": "word-level BLEU-1 accuracy averaged over evaluated SNR list",
        "snr_list_dB": list(snr_list),
        "measured": {"rho": rho_arr, "A": acc_arr, "per_rho": per_rho},
        "fits": fits,
        "recommended": recommended,
        "fit_grid": {"rho": grid_rho, "A": grid_A} if grid_A else None,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\n=== A(rho) 拟合 ===")
    for rho, acc in zip(rho_arr, acc_arr):
        print(f"  rho={rho:.3f}: A={acc:.4f}")
    for name, f_ in fits.items():
        if "r2" in f_:
            if name == "power_law":
                print(f"  power_law : A = {f_['alpha1']:.4f}*rho^{f_['alpha2']:.4f} + {f_['alpha3']:.4f}"
                      f"  (R2={f_['r2']:.4f}, RMSE={f_['rmse']:.4f})")
            else:
                print(f"  logistic  : A = 1/(1+exp(-{f_['beta1']:.4f}*(rho-{f_['beta2']:.4f})))"
                      f"  (R2={f_['r2']:.4f}, RMSE={f_['rmse']:.4f})")
    if recommended:
        print(f"  recommended: {recommended}")
    print(f"  saved -> {out_path}")
    return out


# ======================================================================
# 主程序
# ======================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--calibrate-road", action="store_true",
                    help="Evaluate the frozen traffic codec at physical SNRs and export exact dimensions")
    ap.add_argument("--checkpoint", default=os.path.join(CODE, "results", "sem_deepsc", "best.pth"))
    ap.add_argument("--n-samples", type=int, default=3000)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--n-heads", type=int, default=2)
    ap.add_argument("--d-ff", type=int, default=128)
    ap.add_argument("--k-v", type=int, default=16, help="基准信道编码维度")
    ap.add_argument("--rho-list", default="1.0,0.75,0.5,0.25,0.125")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-vocab", type=int, default=800)
    ap.add_argument("--clip-vocab", type=int, default=800,
                    help="词表截断：仅保留由最高频 N 词组成的句子；0=不截断")
    ap.add_argument("--prefix-dropout", type=float, default=0.35,
                    help="训练时解码器前缀词的遮盖率，迫使模型利用信道；0=关闭")
    ap.add_argument("--save-every", type=int, default=5,
                    help="每多少 epoch 保存一次带 optimizer 的断点 ckpt_last.pth")
    ap.add_argument("--resume", default="", help="从中断的 ckpt_last.pth 恢复")
    args = ap.parse_args()

    device = torch.device("cpu")
    rho_list = [float(x) for x in args.rho_list.split(",")]
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # 数据
    sentences = build_v2x_dataset(args.n_samples, seed=args.seed, clip_vocab=args.clip_vocab)
    vocab = build_vocab(sentences, max_vocab=args.max_vocab)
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
        rho_list=rho_list, n_layers=args.n_layers, n_heads=args.n_heads,
        d_ff=args.d_ff, max_len=20
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[sem] model params: {n_params:,}")

    if args.train:
        print("[sem] training...")
        os.makedirs(os.path.dirname(args.checkpoint), exist_ok=True)
        t0 = time.time()
        start_epoch = 0
        opt_state = None
        if args.resume and os.path.exists(args.resume):
            ck = torch.load(args.resume, map_location=device)
            model.load_state_dict(ck["model"])
            opt_state = ck.get("optimizer")
            start_epoch = int(ck.get("epoch", 0))
            print(f"[sem] resumed from {args.resume} at epoch {start_epoch}", flush=True)
        ckpt_last = os.path.join(os.path.dirname(args.checkpoint), "ckpt_last.pth")
        model = train(model, train_loader, vocab, device, epochs=args.epochs, lr=args.lr,
                     prefix_dropout=args.prefix_dropout, start_epoch=start_epoch,
                     save_every=args.save_every, checkpoint=ckpt_last,
                     optimizer_state=opt_state)
        print(f"[sem] training done in {time.time()-t0:.1f}s")
        os.makedirs(os.path.dirname(args.checkpoint), exist_ok=True)
        torch.save(model.state_dict(), args.checkpoint)
        print(f"[sem] saved → {args.checkpoint}")
        args.eval = True

    if args.calibrate_road:
        if args.train or args.k_v != 16 or sorted(rho_list) != [.25,.30,.40,.55,.70,.85,1.]:
            ap.error("Road calibration requires the frozen seven-head, 16-dimensional codec")
        if set(train_sents).intersection(test_sents):
            raise ValueError("Duplicate sentences across calibration split")
        model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
        heads = sorted(rho_list)
        dims = [model.channel_encoders[f"rho_{str(r).replace('.', '_')}"][-1].out_features
                for r in heads]
        snrs = list(range(-10, 31, 5))
        scores = evaluate_bleu(model, test_loader, vocab, device, heads, snrs)
        result = dict(rho_levels_asc=[d / args.k_v for d in dims], snr_grid_db=snrs,
                      values_bleu1=[[scores[f"rho={r:.3f}_snr={db}dB"] for db in snrs] for r in heads],
                      nominal_heads=heads, dimensions=dims, calibration_sentences=len(test_ds),
                      noise="real unit power, variance 10^(-SNR_dB/10)", seed=args.seed)
        target = os.path.join(os.path.dirname(args.checkpoint), "road_bleu1.json")
        with open(target + ".tmp", "w", encoding="utf8") as f:
            json.dump(result, f, indent=2)
        os.replace(target + ".tmp", target)
        return
    if args.eval:
        if not args.train:
            model.load_state_dict(torch.load(args.checkpoint, map_location=device))
            print(f"[sem] loaded ← {args.checkpoint}")
        print("[sem] evaluating BLEU vs (rho, SNR)...")
        snr_list = [0, 5, 10, 15, 20]
        results = evaluate_bleu(model, test_loader, vocab, device, rho_list, snr_list)

        # 保存结果
        out_dir = os.path.dirname(args.checkpoint)
        with open(os.path.join(out_dir, "greedy_bleu1.json"), "w") as f:
            json.dump(results, f, indent=2)
        print(f"[sem] results → {os.path.join(out_dir, 'greedy_bleu1.json')}")

        # 拟合 A(rho) 曲线
        fit_accuracy_curve(results, rho_list, snr_list,
                           os.path.join(out_dir, "greedy_curve.json"))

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
