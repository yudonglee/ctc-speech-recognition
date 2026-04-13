# src/evaluate.py

"""
模型评估模块

使用编辑距离（Levenshtein Distance）计算 CER 和 WER。
"""

import numpy as np
from src.config import Config
from src.data_pipeline import indices_to_text


def levenshtein_distance(ref, hyp):
    """
    计算两个序列之间的编辑距离（动态规划实现）。

    Args:
        ref: 参考序列（list）
        hyp: 假设序列（list）

    Returns:
        distance: 编辑距离
        n_ref: 参考序列长度
    """
    m, n = len(ref), len(hyp)
    dp = np.zeros((m + 1, n + 1), dtype=np.int32)

    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = min(
                    dp[i - 1][j] + 1,      # 删除
                    dp[i][j - 1] + 1,      # 插入
                    dp[i - 1][j - 1] + 1   # 替换
                )

    return dp[m][n], m


def compute_cer(references, hypotheses):
    """计算字符错误率"""
    total_dist, total_len = 0, 0
    for ref, hyp in zip(references, hypotheses):
        dist, ref_len = levenshtein_distance(list(ref), list(hyp))
        total_dist += dist
        total_len += ref_len
    return total_dist / max(total_len, 1)


def compute_wer(references, hypotheses):
    """计算词错误率"""
    total_dist, total_len = 0, 0
    for ref, hyp in zip(references, hypotheses):
        dist, ref_len = levenshtein_distance(ref.split(), hyp.split())
        total_dist += dist
        total_len += ref_len
    return total_dist / max(total_len, 1)


def evaluate_model(model, dataset, idx_to_char, decode_fn, num_batches=None):
    """
    在数据集上评估模型。

    Args:
        model: CTC 模型
        dataset: tf.data.Dataset
        idx_to_char: 索引到字符的映射
        decode_fn: 解码函数，签名为 fn(logits, lengths, idx_to_char) -> list[str]
        num_batches: 评估的 batch 数（None 表示全部）

    Returns:
        avg_cer, avg_wer
    """
    all_refs = []
    all_hyps = []

    for i, batch in enumerate(dataset):
        if num_batches and i >= num_batches:
            break

        features, labels, feat_lens, label_lens = batch
        logits = model(features, training=False)

        # 解码
        predictions = decode_fn(logits, feat_lens, idx_to_char)

        # 还原真实标签
        for j in range(labels.shape[0]):
            ref_indices = labels[j][:label_lens[j]].numpy().tolist()
            ref_text = indices_to_text(ref_indices, idx_to_char)
            hyp_text = predictions[j] if j < len(predictions) else ''
            all_refs.append(ref_text)
            all_hyps.append(hyp_text)

    cer = compute_cer(all_refs, all_hyps)
    wer = compute_wer(all_refs, all_hyps)

    print(f"\n评估结果:")
    print(f"  CER: {cer*100:.2f}%")
    print(f"  WER: {wer*100:.2f}%")
    print(f"  评估样本数: {len(all_refs)}")

    # 打印几个解码样本
    print(f"\n  解码示例:")
    for i in range(min(5, len(all_refs))):
        print(f"    REF: {all_refs[i]}")
        print(f"    HYP: {all_hyps[i]}")
        print()

    return cer, wer
