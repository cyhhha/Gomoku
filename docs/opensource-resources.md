# 9×9 围棋自博弈开源资料

本项目现阶段的目标是：不使用已有模型权重，从随机初始化开始，跑通 9×9 围棋的自博弈训练闭环。

## 1. KataGo

- 源码：<https://github.com/lightvector/KataGo>
- 自博弈训练说明：<https://github.com/lightvector/KataGo/blob/master/SelfplayTraining.md>
- 单机同步训练脚本：<https://github.com/lightvector/KataGo/blob/master/python/selfplay/synchronous_loop.sh>
- 训练配置说明：<https://github.com/lightvector/KataGo/blob/master/cpp/configs/training/README.md>
- 9×9 及更小棋盘配置：<https://github.com/lightvector/KataGo/blob/master/cpp/configs/training/selfplay1_maxsize9.cfg>
- 网络结构配置：<https://github.com/lightvector/KataGo/blob/master/python/katago/train/modelconfigs.py>
- 方法论文：<https://arxiv.org/abs/1902.10565>

KataGo 是本项目的首选实现。它包含完整的自博弈、数据打乱、PyTorch 训练、模型导出和新旧模型对战流程，并且可以在模型目录为空时用随机对局生成第一批训练数据。

现有小棋盘配置默认混合 7×7、8×8 和 9×9。若只训练 9×9，需要将棋盘尺寸配置改为仅包含 9，并关闭矩形棋盘。初期建议使用 `b6c96` 小网络；仅验证程序时可以使用更小的 `b4c32`。

## 2. MiniZero

- 源码：<https://github.com/rlglab/minizero>
- 论文：<https://rlg.iis.sinica.edu.tw/papers/minizero/>

MiniZero 是 AlphaZero、MuZero 和 Gumbel AlphaZero 的通用训练框架，官方示例直接支持 9×9 围棋。它适合用于理解简化的训练流程，或与 KataGo 的训练结果交叉验证；本项目暂不将它作为主实现。

## 3. Minigo

- 源码：<https://github.com/tensorflow/minigo>
- 训练结果记录：<https://github.com/tensorflow/minigo/blob/master/RESULTS.md>

Minigo 提供了从随机模型开始训练 9×9 围棋的完整示例和历史实验结果。项目已经归档，且依赖较旧的 TensorFlow 技术栈，因此只作为算法和实验设计参考。

## 4. AlphaGo Zero / AlphaZero

- AlphaGo Zero 论文：<https://discovery.ucl.ac.uk/id/eprint/10045895/>
- DeepMind 介绍：<https://deepmind.google/blog/alphago-zero-starting-from-scratch/>
- AlphaZero 论文：<https://arxiv.org/abs/1712.01815>

这些资料说明了策略价值网络、MCTS 和自博弈迭代的基本原理，也是“不使用棋谱也能从随机权重开始学习”的理论与实验依据。

## 推荐使用顺序

1. 使用 KataGo 作为正式代码基础。
2. 先运行单机同步闭环：随机对局、数据打乱、训练、导出、再次自博弈。
3. 使用 MiniZero 对照理解一个更简洁的 9×9 AlphaZero 实现。
4. 使用 Minigo 的历史结果和 AlphaGo Zero 论文检查实验设计。

## KataGo 使用的主要语言

- **C++**：围棋规则、MCTS、推理、自博弈和模型对战。
- **Python + PyTorch**：数据处理、神经网络训练和模型导出。
- **Bash**：串联自博弈、打乱、训练、导出等步骤。
- **配置文件**：控制棋盘尺寸、MCTS visits、线程、规则和训练参数。
