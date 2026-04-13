# main.py

"""
CTC 语音识别系统 - 主训练脚本

运行方式: python main.py
"""

import glob
from src.config import Config
from src.build_vocab import build_vocabulary
from src.data_pipeline import parse_librispeech, create_dataset
from src.train import CTCTrainer
from src.decode import ctc_greedy_decode, ctc_beam_search_decode_tf
from src.evaluate import evaluate_model


def main():
    # ============ Step 1: 构建词表 ============
    print("=" * 60)
    print("Step 1: 构建字符集词表")
    print("=" * 60)
    char_to_idx, idx_to_char = build_vocabulary()
    print(f"字符集大小: {Config.vocab_size}")

    # ============ Step 2: 解析数据集 ============
    print("\n" + "=" * 60)
    print("Step 2: 解析数据集")
    print("=" * 60)
    train_samples = parse_librispeech(Config.data_dir, "train-clean-100")
    val_samples = parse_librispeech(Config.data_dir, "test-clean")

    # ============ Step 3: 构建数据 Pipeline ============
    print("\n" + "=" * 60)
    print("Step 3: 构建数据 Pipeline")
    print("=" * 60)
    train_dataset = create_dataset(train_samples, char_to_idx, is_training=True)
    val_dataset = create_dataset(val_samples, char_to_idx, is_training=False)
    print("数据 Pipeline 构建完成")

    # ============ Step 4: 训练模型 ============
    print("\n" + "=" * 60)
    print("Step 4: 开始训练")
    print("=" * 60)
    trainer = CTCTrainer()
    trainer.model.summary()
    trainer.train(train_dataset, val_dataset, idx_to_char)

    # ============ Step 5: 最终评估 ============
    print("\n" + "=" * 60)
    print("Step 5: 最终评估")
    print("=" * 60)

    # 加载最优模型
    ckpts = sorted(glob.glob(f"{Config.checkpoint_dir}/model_*.h5"))
    if ckpts:
        trainer.load_checkpoint(ckpts[-1])

    # Greedy Decode 评估
    print("\n--- Greedy Decoding ---")
    cer_greedy, wer_greedy = evaluate_model(
        trainer.model, val_dataset, idx_to_char, ctc_greedy_decode
    )

    # Beam Search 评估
    print("\n--- Beam Search Decoding (W=25) ---")
    cer_beam, wer_beam = evaluate_model(
        trainer.model, val_dataset, idx_to_char, ctc_beam_search_decode_tf
    )

    # ============ 结果汇总 ============
    print("\n" + "=" * 60)
    print("实验结果汇总")
    print("=" * 60)
    print(f"  Greedy Decoding    - CER: {cer_greedy*100:.2f}%  WER: {wer_greedy*100:.2f}%")
    print(f"  Beam Search (W=25) - CER: {cer_beam*100:.2f}%  WER: {wer_beam*100:.2f}%")


if __name__ == "__main__":
    main()
