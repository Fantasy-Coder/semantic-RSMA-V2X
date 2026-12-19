# -*- coding: utf-8 -*-
"""v2x_beta_by_complexity.py —— 用真实 DeepSC 数据验证：任务复杂度 → β。

假设：复杂句子（长、词汇多样）的 A(ρ) 曲线比简单句子更陡（β 更高）。

方法：
  1. 把 DeepSC 测试集按句子长度分为"简单"和"复杂"两组
  2. 分别评估各组的 BLEU 精度（在现有 checkpoint 上）
  3. 从精度曲线提取有效 β
  4. 验证：复杂句子 β > 简单句子 β

这用真实数据验证我们的任务映射（无需合成曲线）。
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "scripts"))

OUT = os.path.join(CODE, "results", "beta_by_complexity")
os.makedirs(OUT, exist_ok=True)

# DeepSC 模型参数（与训练时一致）
D_MODEL = 64
K_V = 16
NUM_LAYERS = 2
NUM_HEADS = 2
DFF = 128
MAX_LEN = 20
VOCAB_SIZE = 800


def load_test_data():
    """加载测试数据并按复杂度分组。"""
    data_path = os.path.join(CODE, "data", "v2x_real_sentences.txt")
    if not os.path.exists(data_path):
        print("ERROR: no test data found")
        return None, None

    sentences = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                sentences.append(s)

    # 取后半部分作为测试集（与训练脚本一致）
    n_test = min(1000, len(sentences) // 5)
    test_sents = sentences[-n_test:]

    # 按长度分组
    lengths = [len(s.split()) for s in test_sents]
    median_len = np.median(lengths)

    simple = [(s, l) for s, l in zip(test_sents, lengths) if l <= median_len]
    complex_ = [(s, l) for s, l in zip(test_sents, lengths) if l > median_len]

    return simple, complex_


def extract_beta(accuracies, rhos):
    """从精度数据提取 β。"""
    # A(ρ) = A_max × ρ^β → β = ln(A/A_max) / ln(ρ)
    a_max = accuracies[0]  # ρ=1.0 时的精度
    betas = []
    for i in range(1, len(rhos)):
        if rhos[i] < 1.0 and accuracies[i] > 0 and a_max > 0:
            ratio = accuracies[i] / a_max
            if ratio > 0 and ratio < 1:
                beta = np.log(ratio) / np.log(rhos[i])
                betas.append(beta)
    return np.mean(betas) if betas else 0.0


def main():
    print("=== 用真实 DeepSC 数据验证：复杂度 → β ===\n")

    # 加载数据
    simple, complex_ = load_test_data()
    if simple is None:
        return

    print(f"简单组: {len(simple)} 句 (中位长度 {np.median([l for _,l in simple]):.0f} 词)")
    print(f"复杂组: {len(complex_)} 句 (中位长度 {np.median([l for _,l in complex_]):.0f} 词)")

    # 加载已训练的 DeepSC 模型
    import torch
    ckpt_path = os.path.join(CODE, "results", "sem_deepsc", "best.pth")
    if not os.path.exists(ckpt_path):
        print("ERROR: no checkpoint found")
        return

    # 构建模型（与训练时的参数完全一致）
    from v2x_semantic_deepsc import DeepSCVariable, build_vocab

    # 用训练时的 vocab 构建（同样的 clip_vocab=800 和数据）
    all_sentences = []
    data_path_full = os.path.join(CODE, "data", "v2x_real_sentences.txt")
    with open(data_path_full, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                all_sentences.append(s)

    # 构建与训练一致的 vocab
    vocab = build_vocab(all_sentences, max_vocab=800)
    actual_vocab_size = len(vocab)

    # 从 checkpoint 推断 vocab_size
    state_dict = torch.load(ckpt_path, map_location="cpu")
    actual_vocab_size = state_dict["encoder.embed.weight"].shape[0]

    # 训练时用的 rho_list
    TRAIN_RHO_LIST = [1.0, 0.85, 0.7, 0.55, 0.4, 0.3, 0.25]

    model = DeepSCVariable(
        vocab_size=actual_vocab_size, d_model=D_MODEL, k_v=K_V,
        rho_list=TRAIN_RHO_LIST,
        n_layers=NUM_LAYERS, n_heads=NUM_HEADS, d_ff=DFF, max_len=MAX_LEN
    )
    model.load_state_dict(state_dict)
    model.eval()

    # 为各组评估精度
    def eval_group(sentences_with_len, group_name):
        results = {}
        for rho in [1.0, 0.5, 0.25]:
            key = f"rho_{str(rho).replace('.', '_')}"
            accs = []
            with torch.no_grad():
                for sent, _ in sentences_with_len[:100]:  # 最多100句
                    # 编码
                    words = sent.lower().split()[:MAX_LEN-2]
                    idxs = [vocab.get(w, vocab.get("<UNK>", 3)) for w in words]
                    idxs = [1] + idxs + [2]  # START + words + END
                    idxs = idxs[:MAX_LEN]
                    while len(idxs) < MAX_LEN:
                        idxs.append(0)
                    src = torch.tensor([idxs], dtype=torch.long)

                    trg_inp = src[:, :-1]
                    pred = model(src, trg_inp, rho, snr_db=10, pad_idx=0)
                    pred_words = pred.argmax(dim=-1)

                    # 计算词级准确率
                    ref = [vocab.get(w, "<UNK>") for w in words]
                    hyp = []
                    for idx in pred_words[0].cpu().numpy():
                        w = list(vocab.keys())[list(vocab.values()).index(idx)] if idx in vocab.values() else ""
                        if w in ("<PAD>", "<END>", "<START>"):
                            break
                        hyp.append(w)

                    if ref:
                        from collections import Counter
                        ref_cnt = Counter(ref)
                        hyp_cnt = Counter(hyp)
                        match = sum((ref_cnt & hyp_cnt).values())
                        accs.append(match / max(len(ref), 1))

            results[rho] = np.mean(accs) if accs else 0
            print(f"  {group_name} ρ={rho:.2f}: A={results[rho]:.4f} (n={len(accs)})")

        return results

    print(f"\n--- 简单组 ---")
    acc_simple = eval_group(simple, "简单")
    print(f"\n--- 复杂组 ---")
    acc_complex = eval_group(complex_, "复杂")

    # 提取 β
    rhos = [1.0, 0.5, 0.25]
    beta_simple = extract_beta([acc_simple[r] for r in rhos], rhos)
    beta_complex = extract_beta([acc_complex[r] for r in rhos], rhos)

    print(f"\n=== β 对比 ===")
    print(f"  简单组 β = {beta_simple:.3f}")
    print(f"  复杂组 β = {beta_complex:.3f}")
    print(f"  比值: {beta_complex/beta_simple:.1f}× " if beta_simple > 0 else "")

    if beta_complex > beta_simple:
        print(f"  ✓ 复杂句子 β 更高 → 验证了任务复杂度 → β 映射")
    else:
        print(f"  ✗ 复杂句子 β 未显著高于简单组（可能样本量不够或差异太微妙）")

    # 保存
    results = {
        "beta_simple": float(beta_simple),
        "beta_complex": float(beta_complex),
        "acc_simple": {str(k): v for k, v in acc_simple.items()},
        "acc_complex": {str(k): v for k, v in acc_complex.items()},
        "n_simple": len(simple),
        "n_complex": len(complex_),
    }
    with open(os.path.join(OUT, "beta_by_complexity.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[beta-complexity] saved → {OUT}")


if __name__ == "__main__":
    main()
