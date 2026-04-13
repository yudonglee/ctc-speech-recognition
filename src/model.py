# src/model.py

"""
CTC 语音识别模型定义

架构：多层 BiLSTM + 全连接层

回顾 Part 1 第 5 节中的模型结构图：
- RNN 部分：本实现使用 3 层 BiLSTM（比原论文中的单层更深）
- 输出层：Dense(vocab_size)，输出 logits（不加 Softmax！）
- 训练时：CTC Loss 内部自行做 Softmax
- 解码时：CTC Decode 内部自行做 Softmax
"""

import tensorflow as tf
from src.config import Config


def build_ctc_model(vocab_size=Config.vocab_size, input_dim=Config.n_mfcc):
    """
    构建 CTC 语音识别模型。

    Args:
        vocab_size: 字符集大小（包括 blank），本实验为 28
        input_dim: 输入特征维度，默认 39

    Returns:
        model: tf.keras.Model 实例
    """

    # ============ 输入层 ============
    input_features = tf.keras.Input(
        shape=(None, input_dim),
        dtype=tf.float32,
        name="input_features"
    )

    x = input_features

    # ============ BiLSTM 层 ============
    for i in range(Config.num_rnn_layers):
        # return_sequences=True: 返回每个时间步的输出，而非仅最后一步
        # 这对 CTC 至关重要——CTC 需要每个时间步都有输出！
        #
        # 注意：LSTM 的 dropout 参数只在 training=True 时生效，
        # 这里不额外加 Dropout 层，避免双重 dropout。
        lstm = tf.keras.layers.LSTM(
            units=Config.rnn_units,
            return_sequences=True,
            dropout=Config.dropout_rate,    # 输入到隐藏层的 dropout
            recurrent_dropout=0,            # 设为 0 以兼容 cuDNN 加速
            name=f"lstm_{i}"
        )

        if Config.use_bidirectional:
            x = tf.keras.layers.Bidirectional(
                lstm,
                merge_mode='concat',   # 前向和后向的输出拼接
                name=f"bilstm_{i}"
            )(x)
            # 拼接后维度: (batch, time_steps, rnn_units * 2) = (batch, T, 512)
        else:
            x = lstm(x)
            # 维度: (batch, time_steps, rnn_units) = (batch, T, 256)

    # ============ 输出层 ============
    # 全连接层：将 LSTM 输出投影到字符集大小
    # 注意：输出 logits（无激活函数），不加 Softmax！
    # tf.nn.ctc_loss 和 tf.nn.ctc_beam_search_decoder 都接受 logits 输入，
    # 内部自行做 log_softmax / softmax。
    # 如果这里多加一层 Softmax，等于做了两次 Softmax，训练将完全不收敛！
    logits = tf.keras.layers.Dense(
        vocab_size,
        activation=None,        # 输出 logits
        name="output_dense"
    )(x)
    # logits.shape = (batch, time_steps, vocab_size)

    model = tf.keras.Model(
        inputs=input_features,
        outputs=logits,
        name="ctc_speech_recognition"
    )

    return model


# ============ 快速测试 ============
if __name__ == "__main__":
    model = build_ctc_model()
    model.summary()

    # 模拟输入测试
    dummy_input = tf.random.normal((2, 300, 39))  # batch=2, 300帧, 39维
    output = model(dummy_input, training=False)
    print(f"\n输入形状: {dummy_input.shape}")
    print(f"输出形状: {output.shape}")
    # 预期输出: (2, 300, 28)
    # 解释: 每个时间步输出一个 28 维的 logits 向量，
    #        对应 28 个字符（含 blank）的未归一化分数
