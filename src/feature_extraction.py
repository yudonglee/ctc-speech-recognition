# src/feature_extraction.py

"""
音频特征提取模块

将原始音频波形转换为 MFCC 特征序列，供模型输入使用。
每一帧（10ms）的音频生成一个 39 维的特征向量，
因此一段 T 秒的音频会生成约 T × 100 帧的特征序列。

回顾 Part 1 第3节中的定义：
- 输入序列 x = (x_1, x_2, ..., x_T)，其中每个 x_t 是一个 39 维向量
- T = 音频时长（秒）× 100（因为帧移为 10ms）
"""

import numpy as np
import librosa
import soundfile as sf
from src.config import Config


def load_audio(audio_path, target_sr=Config.sample_rate):
    """
    加载音频文件并重采样到目标采样率。

    Args:
        audio_path: 音频文件路径（支持 .wav, .flac 等格式）
        target_sr: 目标采样率，默认 16000 Hz

    Returns:
        audio: 一维 numpy 数组，归一化到 [-1, 1]
        sr: 采样率
    """
    audio, sr = sf.read(audio_path)

    # 如果是多声道，取第一个声道
    if len(audio.shape) > 1:
        audio = audio[:, 0]

    # 重采样
    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    # 归一化
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val

    return audio, sr


def extract_mfcc(audio, sr=Config.sample_rate):
    """
    从音频波形中提取 MFCC 特征。

    提取过程：
    1. 计算 13 维 MFCC 基础系数
    2. 计算一阶差分（delta），捕捉特征随时间的变化速率
    3. 计算二阶差分（delta-delta），捕捉变化的加速度
    4. 拼接三者得到 39 维特征向量

    Args:
        audio: 一维音频波形数组
        sr: 采样率

    Returns:
        features: numpy 数组，shape = (time_steps, 39)
                  其中 time_steps ≈ 音频时长（秒） × 100
    """
    # Step 1: 计算 13 维 MFCC
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=13,              # 取前 13 个 MFCC 系数
        n_fft=Config.n_fft,     # FFT 窗口大小
        hop_length=Config.hop_length,  # 帧移：160个采样点 = 10ms
        win_length=Config.win_length,  # 帧长：400个采样点 = 25ms
        n_mels=Config.n_mels    # Mel 滤波器数量
    )
    # mfcc.shape = (13, time_steps)

    # Step 2: 计算一阶差分（Delta）
    # Delta 特征反映了 MFCC 在时间维度上的变化趋势
    delta = librosa.feature.delta(mfcc, order=1)

    # Step 3: 计算二阶差分（Delta-Delta）
    # 反映变化的加速度，对于捕捉语音的动态特性很重要
    delta2 = librosa.feature.delta(mfcc, order=2)

    # Step 4: 拼接三者
    features = np.concatenate([mfcc, delta, delta2], axis=0)
    # features.shape = (39, time_steps)

    # 转置为 (time_steps, 39)，符合 RNN 输入格式：(序列长度, 特征维度)
    features = features.T

    # Step 5: 特征标准化（零均值，单位方差）
    # 这一步对模型训练非常重要，可以加速收敛并提升最终效果
    mean = np.mean(features, axis=0)
    std = np.std(features, axis=0)
    features = (features - mean) / (std + 1e-8)  # 加 epsilon 防止除零

    return features.astype(np.float32)


def extract_features_from_file(audio_path):
    """
    从音频文件直接提取特征的便捷函数。

    Args:
        audio_path: 音频文件路径

    Returns:
        features: numpy 数组，shape = (time_steps, 39)
    """
    audio, sr = load_audio(audio_path)

    # 限制最大音频长度，避免内存溢出
    max_samples = int(Config.max_audio_length * sr)
    if len(audio) > max_samples:
        audio = audio[:max_samples]

    features = extract_mfcc(audio, sr)
    return features


# ============ 可视化辅助函数 ============

def plot_features(audio_path, save_path=None):
    """
    可视化音频波形和 MFCC 特征，帮助直观理解特征提取过程。
    """
    import matplotlib.pyplot as plt

    audio, sr = load_audio(audio_path)
    features = extract_mfcc(audio, sr)

    fig, axes = plt.subplots(3, 1, figsize=(14, 10))

    # 1. 原始波形
    time_axis = np.arange(len(audio)) / sr
    axes[0].plot(time_axis, audio, linewidth=0.5)
    axes[0].set_title("Raw Waveform")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")

    # 2. MFCC 特征（前13维）
    axes[1].imshow(features[:, :13].T, aspect='auto', origin='lower', cmap='viridis')
    axes[1].set_title("MFCC Features (13-dim)")
    axes[1].set_xlabel("Frame Index")
    axes[1].set_ylabel("MFCC Coefficient")

    # 3. 完整 39 维特征
    axes[2].imshow(features.T, aspect='auto', origin='lower', cmap='viridis')
    axes[2].set_title("Full Features (39-dim: MFCC + Delta + Delta-Delta)")
    axes[2].set_xlabel("Frame Index")
    axes[2].set_ylabel("Feature Dimension")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()

    print(f"音频时长: {len(audio)/sr:.2f}s")
    print(f"特征维度: {features.shape}")
    print(f"帧数 (time_steps): {features.shape[0]}")
