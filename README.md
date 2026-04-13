# CTC Speech Recognition Demo

基于 TensorFlow 2.x 实现的端到端 CTC 语音识别系统Demo。

本项目是 [CTC Algorithm Explained](https://yudonglee.me/ctc-explained/) 系列博客的配套代码（Part 3: CTC Demo by Speech Recognition）。

## 项目结构

```
ctc-speech-recognition/
├── src/
│   ├── config.py             # 超参数配置
│   ├── build_vocab.py        # 字符集词表构建
│   ├── feature_extraction.py # 音频 MFCC 特征提取
│   ├── data_pipeline.py      # 数据加载与预处理 (tf.data)
│   ├── model.py              # BiLSTM + CTC 模型定义
│   ├── train.py              # 训练模块 (CTC Loss + 梯度裁剪)
│   ├── decode.py             # 解码模块 (Greedy / Beam Search)
│   └── evaluate.py           # 评估模块 (CER / WER)
├── main.py                   # 主入口
├── requirements.txt
└── README.md
```

## 环境安装

```bash
# 创建虚拟环境（推荐）
conda create -n ctc-asr python=3.8 -y
conda activate ctc-asr

# 安装依赖
pip install -r requirements.txt
```

## 数据准备

本项目使用 [LibriSpeech](https://www.openslr.org/12/) 数据集：

```bash
# 下载 train-clean-100（约 6.3GB）
wget https://www.openslr.org/resources/12/train-clean-100.tar.gz
tar -xzf train-clean-100.tar.gz -C data/raw/

# 下载 test-clean（约 346MB）
wget https://www.openslr.org/resources/12/test-clean.tar.gz
tar -xzf test-clean.tar.gz -C data/raw/
```

## 训练

```bash
python main.py
```

训练过程可通过 TensorBoard 监控：

```bash
tensorboard --logdir logs/
```

## 模型架构

- **特征提取**: 39 维 MFCC（13 MFCC + 13 Delta + 13 Delta-Delta）
- **编码器**: 3 层 BiLSTM（256 units × 2 directions = 512 dim）
- **输出层**: Dense(28)，输出 logits（26 字母 + 空格 + blank）
- **损失函数**: CTC Loss（TensorFlow 内置 Forward-Backward 算法）
- **解码**: Greedy Decoding / Beam Search（束宽 25）

## 预期效果

在 LibriSpeech test-clean 上的基线结果：

| 解码方法 | CER | WER |
|---------|-----|-----|
| Greedy Decoding | ~15-20% | ~45-55% |
| Beam Search (W=25) | ~13-18% | ~40-50% |

## 相关文章

- [Part 1: Training the Network（训练算法篇）](https://yudonglee.me/ctc-explained/)
- [Part 2: Decoding the Network（解码算法篇）](https://yudonglee.me/ctc-explained-part2/)
- [Part 3: CTC Demo by Speech Recognition（语音识别实战篇）](https://yudonglee.me/ctc-explained-part3/)

## References

1. Graves et al., *Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with RNNs.* ICML, 2006.
2. Panayotov et al., *LibriSpeech: an ASR Corpus Based on Public Domain Audio Books.* ICASSP, 2015.
3. TensorFlow CTC API: https://www.tensorflow.org/api_docs/python/tf/nn/ctc_loss

## License

MIT
