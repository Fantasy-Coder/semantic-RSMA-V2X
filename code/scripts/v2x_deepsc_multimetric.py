# -*- coding: utf-8 -*-
"""v2x_deepsc_multimetric.py —— 对重训后的 DeepSC 做多指标评估（BLEU-1..4 / exact match）。

之前 A(ρ) 用「简化 word-level BLEU-1」（一元词匹配比例）。这里在同一模型/同一 (rho,snr) 网格上
补算标准 BLEU-1/2/3/4（含 brevity penalty、n-gram 精度）与句级 exact match，
看更"语义"的度量是否对压缩更敏感。
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter

import numpy as np
import torch
from torch.utils.data import DataLoader

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(SCRIPTS)
sys.path.insert(0, CODE)
sys.path.insert(0, SCRIPTS)

import v2x_semantic_deepsc as sd  # noqa: E402

OUT = os.path.join(CODE, "results", "sem_deepsc_big")
RHO_LIST = [1.0, 0.85, 0.70, 0.55, 0.40, 0.30, 0.25]
SNR_LIST = [0, 5, 10, 15, 20]


def ngram_counts(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def sent_bleu_n(ref, hyp, n):
    if not hyp or not ref:
        return 0.0
    ps = []
    for k in range(1, n + 1):
        rc = ngram_counts(ref, k); hc = ngram_counts(hyp, k)
        match = sum((rc & hc).values())
        ps.append(match / max(len(hyp) - k + 1, 1))
    if any(p <= 0 for p in ps):
        return 0.0
    bp = 1.0 if len(hyp) >= len(ref) else math.exp(1 - len(ref) / max(len(hyp), 1))
    return bp * math.exp(sum(math.log(p) for p in ps) / n)


def main():
    device = torch.device("cpu")
    torch.manual_seed(42)
    sentences = sd.build_v2x_dataset(5000, seed=42, clip_vocab=800)
    vocab = sd.build_vocab(sentences, max_vocab=800)
    n_train = int(0.8 * len(sentences))
    test_sents = sentences[n_train:]
    test_ds = sd.V2XTextDataset(test_sents, vocab)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)
    idx_to_word = {v: k for k, v in vocab.items()}

    model = sd.DeepSCVariable(vocab_size=len(vocab), d_model=128, k_v=16, rho_list=RHO_LIST,
                              n_layers=4, n_heads=4, d_ff=256, max_len=20)
    ck = os.path.join(OUT, "best.pth")
    if not os.path.exists(ck):
        ck = os.path.join(CODE, "results", "sem_deepsc", "best.pth")
    model.load_state_dict(torch.load(ck, map_location=device))
    model.eval()

    out = {}
    with torch.no_grad():
        for rho in RHO_LIST:
            for snr in SNR_LIST:
                b1s, b2s, b4s, ems = [], [], [], []
                for batch in test_loader:
                    batch = batch.to(device)
                    pred = model(batch, batch[:, :-1], rho, snr, vocab["<PAD>"])
                    pred_words = pred.argmax(dim=-1)
                    for i in range(batch.size(0)):
                        ref = [idx_to_word.get(int(v), "") for v in batch[i].cpu().numpy()]
                        hyp = [idx_to_word.get(int(v), "") for v in pred_words[i].cpu().numpy()]
                        if "<PAD>" in ref:
                            ref = ref[:ref.index("<PAD>")]
                        if "<PAD>" in hyp:
                            hyp = hyp[:hyp.index("<PAD>")]
                        ref = [w for w in ref if w not in ("<START>", "<END>", "<PAD>")]
                        hyp = [w for w in hyp if w not in ("<START>", "<END>", "<PAD>")]
                        if not ref:
                            continue
                        b1s.append(sent_bleu_n(ref, hyp, 1))
                        b2s.append(sent_bleu_n(ref, hyp, 2))
                        b4s.append(sent_bleu_n(ref, hyp, 4))
                        ems.append(1.0 if ref == hyp else 0.0)
                key = f"rho={rho:.3f}_snr={snr:.0f}dB"
                out[key] = {"bleu1": float(np.mean(b1s)), "bleu2": float(np.mean(b2s)),
                            "bleu4": float(np.mean(b4s)), "exact": float(np.mean(ems))}
                print(f"{key}: bleu1={out[key]['bleu1']:.4f} bleu2={out[key]['bleu2']:.4f} "
                      f"bleu4={out[key]['bleu4']:.4f} exact={out[key]['exact']:.4f}", flush=True)

    with open(os.path.join(OUT, "multimetric.json"), "w") as f:
        json.dump(out, f, indent=2)

    # 按 rho 汇总（SNR 平均）
    print("\n=== rho 平均 ===")
    for rho in RHO_LIST:
        ks = [f"rho={rho:.3f}_snr={s}dB" for s in SNR_LIST]
        print(f"rho={rho:.2f}  bleu1={np.mean([out[k]['bleu1'] for k in ks]):.4f} "
              f"bleu2={np.mean([out[k]['bleu2'] for k in ks]):.4f} "
              f"bleu4={np.mean([out[k]['bleu4'] for k in ks]):.4f} "
              f"exact={np.mean([out[k]['exact'] for k in ks]):.4f}")


if __name__ == "__main__":
    main()
