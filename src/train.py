# src/train.py

"""
CTC 模型训练模块

核心流程：
1. 模型前向传播 → 得到 logits
2. 计算 CTC Loss（TF 内部使用 Forward-Backward 算法）
3. 反向传播 → 计算梯度（对应 Part 1 第 7 节的 CTC Loss 求导）
4. 梯度裁剪 → 更新参数
"""

import os
import time
import numpy as np
import tensorflow as tf
from tqdm import tqdm
from src.config import Config
from src.model import build_ctc_model
from src.data_pipeline import parse_librispeech, create_dataset, indices_to_text
from src.decode import ctc_greedy_decode
from src.evaluate import compute_cer, compute_wer


def compute_ctc_loss(logits, labels, logit_lengths, label_lengths):
    """
    计算 CTC Loss。

    这里直接调用 TensorFlow 的 tf.nn.ctc_loss，其内部实现了
    Part 1 第 6 节中的 Forward-Backward 动态规划算法：

    1. 对 logits 做 log_softmax 得到每个时间步的对数概率分布
    2. 构建扩展标签序列 l'（插入 blank）
    3. 前向传播：计算前向概率 alpha(s, t)
    4. 后向传播：计算后向概率 beta(s, t)
    5. 综合前向和后向概率计算 p(z|x)
    6. 取负对数得到 CTC Loss

    Args:
        logits:         模型输出，shape = (batch, max_time, vocab_size)
        labels:         标签索引，shape = (batch, max_label_len)
        logit_lengths:  每条样本的有效帧数，shape = (batch,)
        label_lengths:  每条样本的有效标签长度，shape = (batch,)

    Returns:
        loss: 标量，batch 内所有样本的平均 CTC Loss
    """
    # tf.nn.ctc_loss 要求 logits 的时间维度在第一维（当 logits_time_major=True 时）
    # 转置: (batch, time, vocab) -> (time, batch, vocab)
    logits_transposed = tf.transpose(logits, perm=[1, 0, 2])

    # 调用 CTC Loss
    # blank_index 默认为 vocab_size - 1（即最后一个索引 = 27），
    # 与我们的词表设计一致，因此无需额外指定。
    loss = tf.nn.ctc_loss(
        labels=labels,
        logits=logits_transposed,
        label_length=label_lengths,
        logit_length=logit_lengths,
        logits_time_major=True,       # logits 的第一维是时间
    )
    # loss.shape = (batch,)，每条样本一个 loss 值

    # 返回 batch 平均 loss
    return tf.reduce_mean(loss)


class CTCTrainer:
    """CTC 模型训练器"""

    def __init__(self, vocab_size=Config.vocab_size):
        self.model = build_ctc_model(vocab_size)
        self.optimizer = tf.keras.optimizers.Adam(
            learning_rate=Config.learning_rate
        )
        self.vocab_size = vocab_size

        # TensorBoard 日志
        os.makedirs(Config.log_dir, exist_ok=True)
        self.train_summary_writer = tf.summary.create_file_writer(
            os.path.join(Config.log_dir, "train")
        )
        self.val_summary_writer = tf.summary.create_file_writer(
            os.path.join(Config.log_dir, "val")
        )

    @tf.function(
        input_signature=[
            tf.TensorSpec(shape=[None, None, Config.n_mfcc], dtype=tf.float32),
            tf.TensorSpec(shape=[None, None], dtype=tf.int32),
            tf.TensorSpec(shape=[None], dtype=tf.int32),
            tf.TensorSpec(shape=[None], dtype=tf.int32),
        ]
    )
    def train_step(self, features, labels, feature_lengths, label_lengths):
        """
        单步训练（使用 @tf.function 编译为计算图加速）。

        对应 Part 1 第 7 节的完整流程：
        1. 前向传播 → logits
        2. CTC Loss 计算（Forward-Backward 算法）
        3. 反向传播 → 梯度计算
        4. 梯度裁剪 → 防止梯度爆炸
        5. 参数更新
        """
        with tf.GradientTape() as tape:
            # Step 1: 前向传播
            logits = self.model(features, training=True)

            # Step 2: 计算 CTC Loss
            loss = compute_ctc_loss(
                logits, labels, feature_lengths, label_lengths
            )

        # Step 3: 计算梯度
        gradients = tape.gradient(loss, self.model.trainable_variables)

        # Step 4: 梯度裁剪
        # CTC 训练初期梯度非常不稳定，裁剪是必需的
        gradients, grad_norm = tf.clip_by_global_norm(
            gradients, Config.clip_grad_norm
        )

        # Step 5: 更新参数
        self.optimizer.apply_gradients(
            zip(gradients, self.model.trainable_variables)
        )

        return loss, grad_norm

    @tf.function(
        input_signature=[
            tf.TensorSpec(shape=[None, None, Config.n_mfcc], dtype=tf.float32),
            tf.TensorSpec(shape=[None, None], dtype=tf.int32),
            tf.TensorSpec(shape=[None], dtype=tf.int32),
            tf.TensorSpec(shape=[None], dtype=tf.int32),
        ]
    )
    def val_step(self, features, labels, feature_lengths, label_lengths):
        """验证步骤（不计算梯度，不更新参数）"""
        logits = self.model(features, training=False)
        loss = compute_ctc_loss(
            logits, labels, feature_lengths, label_lengths
        )
        return loss

    def train(self, train_dataset, val_dataset, idx_to_char):
        """
        完整训练流程。

        Args:
            train_dataset: 训练集 tf.data.Dataset
            val_dataset: 验证集 tf.data.Dataset
            idx_to_char: 索引到字符的映射表
        """
        best_val_loss = float('inf')
        no_improve_count = 0

        for epoch in range(Config.epochs):
            start_time = time.time()

            # ======== 训练阶段 ========
            train_losses = []
            for batch in tqdm(train_dataset, desc=f"Epoch {epoch+1}/{Config.epochs} [Train]"):
                features, labels, feat_lens, label_lens = batch
                loss, grad_norm = self.train_step(
                    features, labels, feat_lens, label_lens
                )
                train_losses.append(loss.numpy())

            avg_train_loss = np.mean(train_losses)

            # ======== 验证阶段 ========
            val_losses = []
            for batch in tqdm(val_dataset, desc=f"Epoch {epoch+1}/{Config.epochs} [Val]"):
                features, labels, feat_lens, label_lens = batch
                loss = self.val_step(
                    features, labels, feat_lens, label_lens
                )
                val_losses.append(loss.numpy())

            avg_val_loss = np.mean(val_losses)

            # ======== 日志记录 ========
            elapsed = time.time() - start_time
            current_lr = self.optimizer.learning_rate.numpy()
            print(f"\nEpoch {epoch+1}/{Config.epochs} - "
                  f"Train Loss: {avg_train_loss:.4f} - "
                  f"Val Loss: {avg_val_loss:.4f} - "
                  f"LR: {current_lr:.6f} - "
                  f"Time: {elapsed:.1f}s")

            # TensorBoard 日志
            with self.train_summary_writer.as_default():
                tf.summary.scalar('loss', avg_train_loss, step=epoch)
            with self.val_summary_writer.as_default():
                tf.summary.scalar('loss', avg_val_loss, step=epoch)

            # ======== 模型保存与学习率衰减 ========
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                no_improve_count = 0
                self.save_checkpoint(epoch, avg_val_loss)
                print(f"  -> 保存最优模型 (val_loss: {avg_val_loss:.4f})")
            else:
                no_improve_count += 1
                print(f"  -> 验证集 loss 未改善 ({no_improve_count}/{Config.lr_decay_patience})")

                # 学习率衰减
                if no_improve_count >= Config.lr_decay_patience:
                    old_lr = current_lr
                    new_lr = max(old_lr * Config.lr_decay_factor, 1e-6)
                    self.optimizer.learning_rate.assign(new_lr)
                    no_improve_count = 0
                    print(f"  -> 学习率衰减: {old_lr:.6f} -> {new_lr:.6f}")

            # ======== 每 5 个 epoch 做一次解码示例 ========
            if (epoch + 1) % 5 == 0:
                self._decode_samples(val_dataset, idx_to_char, num_samples=3)

            # ======== Early Stopping ========
            if current_lr <= 1e-6 and no_improve_count >= Config.lr_decay_patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break

        print(f"\n训练完成！最优验证集 Loss: {best_val_loss:.4f}")

    def _decode_samples(self, dataset, idx_to_char, num_samples=3):
        """解码几条验证样本，直观观察模型效果"""
        print("\n  ---- 解码示例 ----")
        for batch in dataset.take(1):
            features, labels, feat_lens, label_lens = batch
            logits = self.model(features, training=False)

            for j in range(min(num_samples, features.shape[0])):
                # Greedy Decode
                pred_list = ctc_greedy_decode(
                    logits[j:j+1], feat_lens[j:j+1], idx_to_char
                )
                # 真实标签
                true_label = indices_to_text(
                    labels[j][:label_lens[j]].numpy().tolist(), idx_to_char
                )
                print(f"  [样本 {j+1}]")
                print(f"    真实: {true_label}")
                print(f"    预测: {pred_list[0]}")
        print("  ------------------\n")

    def save_checkpoint(self, epoch, val_loss):
        """保存模型检查点"""
        os.makedirs(Config.checkpoint_dir, exist_ok=True)
        path = os.path.join(
            Config.checkpoint_dir,
            f"model_epoch{epoch+1}_loss{val_loss:.4f}.h5"
        )
        self.model.save_weights(path)

    def load_checkpoint(self, path):
        """加载模型检查点"""
        self.model.load_weights(path)
        print(f"已加载模型: {path}")
