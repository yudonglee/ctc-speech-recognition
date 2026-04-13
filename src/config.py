# src/config.py

"""
CTC 语音识别系统 - 超参数配置
"""


class Config:
    # ============ 音频特征参数 ============
    sample_rate = 16000          # 采样率（Hz）
    n_mfcc = 39                  # MFCC 特征维度（13维MFCC + 13维一阶差分 + 13维二阶差分）
    n_fft = 512                  # FFT 窗口大小
    hop_length = 160             # 帧移（10ms = 16000 * 0.01）
    win_length = 400             # 帧长（25ms = 16000 * 0.025）
    n_mels = 80                  # Mel 滤波器组数量

    # ============ 模型参数 ============
    rnn_units = 256              # LSTM 隐藏层单元数
    num_rnn_layers = 3           # LSTM 层数
    dropout_rate = 0.3           # Dropout 比例
    use_bidirectional = True     # 是否使用双向 LSTM

    # ============ 训练参数 ============
    batch_size = 32              # 批大小
    epochs = 100                 # 最大训练轮数
    learning_rate = 1e-3         # 初始学习率
    lr_decay_factor = 0.5       # 学习率衰减因子
    lr_decay_patience = 5        # 学习率衰减耐心值
    max_audio_length = 16.0      # 最大音频长度（秒）
    clip_grad_norm = 5.0         # 梯度裁剪阈值

    # ============ 解码参数 ============
    beam_width = 25              # Beam Search 束宽
    lm_weight = 0.0              # 语言模型权重（本篇暂不使用外部LM）
    length_bonus = 0.0           # 长度奖励系数

    # ============ 路径配置 ============
    data_dir = "data/"
    checkpoint_dir = "checkpoints/"
    log_dir = "logs/"

    # ============ 字符集参数 ============
    # blank 放在最后一个索引（index 27），这是 TensorFlow ctc_loss 的默认约定
    vocab_size = 28              # 26字母 + 1空格 + 1blank
    blank_index = 27             # blank 在字符集中的索引
