# src/build_vocab.py

"""
构建字符集词表

CTC 的输出字符集 = 26个英文字母 + 空格 + blank
其中 blank 是 CTC 算法引入的特殊符号（详见 Part 1 第4节），
用于表示"当前时间步无输出"，在映射函数 B 中会被移除。
"""

import json
import os
from src.config import Config


def build_vocabulary():
    """
    构建字符到索引的映射表。

    索引分配规则：
    - index 0:     空格 '<space>'
    - index 1-26:  字母 a-z
    - index 27:    CTC blank 符号

    重要：blank 放在最后一个索引（27），这是 TensorFlow tf.nn.ctc_loss
    的默认约定。如果 blank 放在 index 0，则需要显式传入 blank_index=0，
    且不同 TF 版本的兼容性可能存在问题。将 blank 放在最后可以避免这类隐患。
    """
    vocab = {
        '<space>': 0,   # 空格
    }

    # 26个英文小写字母，index 1-26
    for i, char in enumerate('abcdefghijklmnopqrstuvwxyz'):
        vocab[char] = i + 1

    # blank 放在最后，index 27
    vocab['<blank>'] = Config.blank_index  # 27

    # 反向映射：索引 -> 字符
    idx_to_char = {}
    for k, v in vocab.items():
        if k == '<space>':
            idx_to_char[v] = ' '
        elif k == '<blank>':
            idx_to_char[v] = ''      # blank 映射为空字符串（解码时跳过）
        else:
            idx_to_char[v] = k

    print(f"字符集大小: {len(vocab)}")
    print(f"字符集: {list(vocab.keys())}")
    print(f"blank 索引: {Config.blank_index}")

    # 保存词表
    os.makedirs("data/", exist_ok=True)
    with open("data/vocab.json", "w") as f:
        json.dump({
            "char_to_idx": vocab,
            "idx_to_char": {str(k): v for k, v in idx_to_char.items()},
            "vocab_size": len(vocab),   # 28
            "blank_index": Config.blank_index  # 27
        }, f, indent=2, ensure_ascii=False)

    return vocab, idx_to_char


if __name__ == "__main__":
    vocab, idx_to_char = build_vocabulary()
    # 输出:
    # 字符集大小: 28
    # 字符集: ['<space>', 'a', 'b', ..., 'z', '<blank>']
    # blank 索引: 27
