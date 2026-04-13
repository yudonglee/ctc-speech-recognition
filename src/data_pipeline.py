# src/data_pipeline.py

"""
数据加载与预处理 Pipeline

负责：
1. 解析 LibriSpeech 的目录结构和标注文件
2. 将文本转录转为整数索引序列
3. 构建 tf.data.Dataset，实现高效的数据加载与动态 padding
"""

import os
import json
import numpy as np
import tensorflow as tf
from src.config import Config
from src.feature_extraction import extract_features_from_file


def parse_librispeech(data_dir, split="train-clean-100"):
    """
    解析 LibriSpeech 数据集，返回 (音频路径, 转录文本) 列表。

    Args:
        data_dir: 数据根目录
        split: 数据集分割名称

    Returns:
        samples: [(audio_path, transcript), ...] 的列表
    """
    split_dir = os.path.join(data_dir, "raw", "LibriSpeech", split)
    samples = []

    for speaker_id in sorted(os.listdir(split_dir)):
        speaker_dir = os.path.join(split_dir, speaker_id)
        if not os.path.isdir(speaker_dir):
            continue

        for chapter_id in sorted(os.listdir(speaker_dir)):
            chapter_dir = os.path.join(speaker_dir, chapter_id)
            if not os.path.isdir(chapter_dir):
                continue

            # 读取转录文件
            trans_file = os.path.join(
                chapter_dir, f"{speaker_id}-{chapter_id}.trans.txt"
            )
            if not os.path.exists(trans_file):
                continue

            with open(trans_file, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    # 格式: "19-198-0000 NORTHANGER ABBEY"
                    parts = line.split(" ", 1)
                    if len(parts) < 2:
                        continue
                    utt_id = parts[0]
                    transcript = parts[1].lower()  # 统一转为小写

                    audio_path = os.path.join(chapter_dir, f"{utt_id}.flac")
                    if os.path.exists(audio_path):
                        samples.append((audio_path, transcript))

    print(f"[{split}] 共解析到 {len(samples)} 条样本")
    return samples


def text_to_indices(text, char_to_idx):
    """
    将文本转录转为整数索引序列。

    回顾 Part 1 第3节：
    - 输出标签 z = (z_1, z_2, ..., z_U)
    - 每个 z_u 是字符集中的一个字符
    - 这里我们将字符映射为整数索引，方便模型处理

    例如:
        text = "hello world"
        输出 = [8, 5, 12, 12, 15, 0, 23, 15, 18, 12, 4]
        其中 0 代表空格，其他数字代表对应的字母
    """
    indices = []
    for char in text:
        if char == ' ':
            indices.append(char_to_idx['<space>'])
        elif char in char_to_idx:
            indices.append(char_to_idx[char])
        # 忽略不在字符集中的字符（如标点）
    return indices


def indices_to_text(indices, idx_to_char):
    """
    将整数索引序列转回文本（解码时使用）。

    注意：
    - blank 索引（27）会被映射为空字符串（跳过）
    - 空格索引（0）会被映射为空格
    """
    chars = []
    for idx in indices:
        idx_key = int(idx)
        char = idx_to_char.get(idx_key, '')
        if char:  # 跳过 blank（映射为空字符串）
            chars.append(char)
    return ''.join(chars)


def create_dataset(samples, char_to_idx, is_training=True):
    """
    构建 tf.data.Dataset。

    CTC 训练需要以下四个输入：
    1. features:       音频特征序列，shape = (batch, max_time, 39)
    2. labels:         文本索引序列，shape = (batch, max_label_len)
    3. feature_lengths: 每条样本的实际特征帧数，shape = (batch,)
    4. label_lengths:   每条样本的实际标签长度，shape = (batch,)

    其中 feature_lengths 和 label_lengths 对于 CTC Loss 的计算至关重要——
    它们告诉 CTC 算法每条样本的有效序列长度是多少，
    padding 部分不应参与 Loss 计算。
    """

    def _process_sample(audio_path, transcript):
        """处理单条样本：提取特征 + 文本编码"""
        # 提取 MFCC 特征
        features = extract_features_from_file(audio_path.numpy().decode('utf-8'))

        # 文本转索引
        text = transcript.numpy().decode('utf-8')
        label = text_to_indices(text, char_to_idx)
        label = np.array(label, dtype=np.int32)

        feature_length = np.int32(features.shape[0])
        label_length = np.int32(len(label))

        return features, label, feature_length, label_length

    def tf_process_sample(audio_path, transcript):
        """tf.py_function 封装，使 numpy 操作能在 tf.data 管线中运行"""
        features, label, feat_len, label_len = tf.py_function(
            func=_process_sample,
            inp=[audio_path, transcript],
            Tout=[tf.float32, tf.int32, tf.int32, tf.int32]
        )
        # 设置形状信息（tf.py_function 会丢失形状信息）
        features.set_shape([None, Config.n_mfcc])
        label.set_shape([None])
        feat_len.set_shape([])
        label_len.set_shape([])
        return features, label, feat_len, label_len

    # 构建数据集
    audio_paths = [s[0] for s in samples]
    transcripts = [s[1] for s in samples]

    dataset = tf.data.Dataset.from_tensor_slices((audio_paths, transcripts))

    if is_training:
        dataset = dataset.shuffle(buffer_size=min(len(samples), 10000))

    dataset = dataset.map(
        tf_process_sample,
        num_parallel_calls=tf.data.AUTOTUNE  # 并行处理加速
    )

    # 过滤掉异常样本（特征帧数必须 > 标签长度，这是 CTC 的基本约束）
    dataset = dataset.filter(
        lambda feat, lab, fl, ll: tf.greater(fl, ll)
    )

    # 动态 padding + 分批
    # padding_values 中标签用 blank_index 填充（不会影响 CTC Loss 计算，
    # 因为 label_lengths 已经告诉了 CTC 有效标签的长度）
    dataset = dataset.padded_batch(
        batch_size=Config.batch_size,
        padded_shapes=(
            [None, Config.n_mfcc],  # features: 填充时间维度
            [None],                  # labels: 填充到最长标签
            [],                      # feature_length: 标量，不填充
            []                       # label_length: 标量，不填充
        ),
        padding_values=(
            0.0,                       # 特征用 0.0 填充
            np.int32(Config.blank_index),  # 标签用 blank 索引填充
            np.int32(0),               # feature_length
            np.int32(0)                # label_length
        ),
        drop_remainder=is_training  # 训练时丢弃不完整的最后一个 batch
    )

    dataset = dataset.prefetch(tf.data.AUTOTUNE)  # 预取加速
    return dataset
