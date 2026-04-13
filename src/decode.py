# src/decode.py

"""
CTC 解码模块

实现了三种解码算法：
1. Greedy Decoding（贪心解码）- 对应 Part 2 中的 Best Path Decoding
2. TensorFlow 内置 Beam Search
3. 自定义 Beam Search（带更详细的过程输出）
"""

import numpy as np
import tensorflow as tf
from src.config import Config


def ctc_greedy_decode(logits, logit_lengths, idx_to_char):
    """
    CTC 贪心解码。

    对应 Part 2 中介绍的 Best Path Decoding：
    1. 在每个时间步选择概率最大的字符 → 得到一条路径 pi
    2. 通过映射函数 B 对路径做去重和去 blank → 得到最终标签 z

    映射函数 B 的具体操作（回顾 Part 1 第 4 节）：
    - 先合并相邻的重复字符（如 "aabcc" → "abc"）
    - 再去除路径中所有的 blank 符号

    Args:
        logits:         模型输出，shape = (batch, time, vocab_size)
        logit_lengths:  有效帧数，shape = (batch,)
        idx_to_char:    索引到字符的映射（int -> str）

    Returns:
        results: 解码结果字符串列表
    """
    blank_index = Config.blank_index

    # Step 1: 在每个时间步取 argmax → 得到路径
    predictions = tf.argmax(logits, axis=-1).numpy()

    results = []
    for b in range(predictions.shape[0]):
        length = logit_lengths[b] if hasattr(logit_lengths, '__getitem__') else logit_lengths.numpy()
        if isinstance(length, np.ndarray):
            length = int(length[b]) if length.ndim > 0 else int(length)
        else:
            length = int(length)

        seq = predictions[b][:length]  # 只取有效部分

        # Step 2: 映射函数 B — 去重 + 去 blank
        decoded = []
        prev_idx = -1
        for idx in seq:
            idx = int(idx)
            if idx != blank_index and idx != prev_idx:
                decoded.append(idx)
            prev_idx = idx

        # 转为文本
        text = ''
        for idx in decoded:
            char = idx_to_char.get(idx, '')
            text += char

        results.append(text)

    return results


def ctc_beam_search_decode_tf(logits, logit_lengths, idx_to_char,
                               beam_width=Config.beam_width):
    """
    使用 TensorFlow 内置的 CTC Beam Search 解码。

    对应 Part 2 第 2 节中介绍的 CTC Beam Search Decoding 算法。
    TF 内部实现了完整的 Beam Search 流程，包括 gamma_b / gamma_nb 的递推。

    Args:
        logits:         模型输出，shape = (batch, time, vocab_size)
        logit_lengths:  有效帧数，shape = (batch,)
        idx_to_char:    索引到字符的映射
        beam_width:     束宽 W

    Returns:
        results: 解码结果字符串列表
    """
    # 转置为 time-major: (time, batch, vocab)
    logits_t = tf.transpose(logits, perm=[1, 0, 2])

    # 调用 TF 内置的 Beam Search 解码
    decoded_sparse_list, log_probs = tf.nn.ctc_beam_search_decoder(
        inputs=logits_t,
        sequence_length=logit_lengths,
        beam_width=beam_width,
        top_paths=1           # 只返回概率最高的 1 条路径
    )

    # decoded_sparse_list[0] 是 SparseTensor，转为 dense
    decoded_dense = tf.sparse.to_dense(
        decoded_sparse_list[0], default_value=-1
    ).numpy()

    results = []
    for b in range(decoded_dense.shape[0]):
        text = ''
        for idx in decoded_dense[b]:
            idx = int(idx)
            if idx < 0:  # padding（-1）
                break
            # 注意：ctc_beam_search_decoder 返回的索引已经去除了 blank，
            # 并且索引范围是 [0, num_classes-2]（不包含 blank）。
            # 由于我们的 blank 在最后一个位置（index 27），
            # 返回的索引 0-26 与我们的 char 索引一一对应。
            char = idx_to_char.get(idx, '')
            text += char
        results.append(text)

    return results


def ctc_beam_search_decode_custom(logits_single, logit_length, idx_to_char,
                                   beam_width=Config.beam_width):
    """
    自定义 CTC Beam Search 解码（单条样本版本）。

    完整实现了 Part 2 第 2 节中的算法流程：

    1. 初始化候选集 Omega = {epsilon}（空前缀）
    2. 对每个时间步 t：
       a. 对 Omega 中每个前缀 l，用 blank 和每个字符 c 分别扩展
       b. 正确处理 "扩展字符与末尾字符相同" 的特殊情况
       c. 从扩展结果中保留 top-W 个前缀
    3. 返回最终概率最高的前缀

    关键细节——为什么需要分 gamma_b 和 gamma_nb：
    考虑前缀 l = "a"，如果当前时间步输出字符也是 "a"：
    - 如果上一步输出的是 blank，则这个 "a" 是一个新字符 → 前缀变为 "aa"
    - 如果上一步输出的不是 blank，则这个 "a" 是重复 → 前缀仍为 "a"
    因此必须区分"上一步是否输出了 blank"，这就是 gamma_b 和 gamma_nb 存在的原因。

    Args:
        logits_single: 单条样本的模型输出，shape = (time, vocab_size)
        logit_length:  有效帧数（int）
        idx_to_char:   索引到字符的映射
        beam_width:    束宽 W

    Returns:
        best_text: 最优解码结果字符串
        beam: 完整的 beam 信息（dict，用于调试分析）
    """
    blank_index = Config.blank_index
    T = int(logit_length)
    vocab_size = logits_single.shape[-1]

    # Softmax: logits → 概率
    if isinstance(logits_single, tf.Tensor):
        logits_np = logits_single.numpy()
    else:
        logits_np = logits_single

    probs = np.exp(logits_np[:T] - np.max(logits_np[:T], axis=-1, keepdims=True))
    probs = probs / np.sum(probs, axis=-1, keepdims=True)

    # ============ 初始化 ============
    # 每个候选用 (前缀文本, {p_b, p_nb}) 表示
    # p_b:  当前时刻末尾为 blank 的概率
    # p_nb: 当前时刻末尾为非 blank 字符的概率
    beam = {
        '': {'p_b': 1.0, 'p_nb': 0.0}
    }

    # ============ 逐时间步搜索 ============
    for t in range(T):
        new_beam = {}

        for prefix, scores in beam.items():
            p_b = scores['p_b']
            p_nb = scores['p_nb']
            p_total = p_b + p_nb

            # ---- 情况 1: 用 blank 扩展 ----
            # 输出 blank 不改变前缀，但更新 p_b
            new_p_b = p_total * probs[t, blank_index]
            if prefix not in new_beam:
                new_beam[prefix] = {'p_b': 0.0, 'p_nb': 0.0}
            new_beam[prefix]['p_b'] += new_p_b

            # ---- 情况 2: 用非 blank 字符扩展 ----
            for c_idx in range(vocab_size):
                if c_idx == blank_index:
                    continue

                c_char = idx_to_char.get(c_idx, '')
                if c_char == '':
                    continue

                prob_c = probs[t, c_idx]
                new_prefix = prefix + c_char

                if prefix and c_char == prefix[-1]:
                    # 特殊情况：扩展字符与末尾字符相同
                    # (a) 上一步是 blank → 新字符 → 前缀变为 l + c
                    if new_prefix not in new_beam:
                        new_beam[new_prefix] = {'p_b': 0.0, 'p_nb': 0.0}
                    new_beam[new_prefix]['p_nb'] += p_b * prob_c

                    # (b) 上一步不是 blank → 重复 → 前缀不变（仍为 l）
                    if prefix not in new_beam:
                        new_beam[prefix] = {'p_b': 0.0, 'p_nb': 0.0}
                    new_beam[prefix]['p_nb'] += p_nb * prob_c
                else:
                    # 普通情况：扩展字符与末尾字符不同
                    if new_prefix not in new_beam:
                        new_beam[new_prefix] = {'p_b': 0.0, 'p_nb': 0.0}
                    new_beam[new_prefix]['p_nb'] += p_total * prob_c

        # ---- 剪枝：保留 top-W ----
        sorted_beam = sorted(
            new_beam.items(),
            key=lambda x: x[1]['p_b'] + x[1]['p_nb'],
            reverse=True
        )[:beam_width]

        beam = dict(sorted_beam)

    # ============ 返回最优结果 ============
    best_prefix = max(
        beam.items(),
        key=lambda x: x[1]['p_b'] + x[1]['p_nb']
    )

    return best_prefix[0], beam
