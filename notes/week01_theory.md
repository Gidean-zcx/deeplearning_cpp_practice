# 深度学习基础与 week01 项目数学原理总览

本文件系统梳理 week01 项目的全部理论基础，并与代码实现逐一对应，帮助学习者从数学到工程完整建立认知。内容覆盖矩阵与线性代数、前向传播、反向传播与链式法则、激活函数、损失函数、优化器、训练流程与批次、计算图与缓存、梯度检查与数值稳定性等主题。

## 1. 矩阵与线性代数基础

- 向量/矩阵表示
  - 输入批 `X ∈ R^{m×d}`：`m` 为样本数，`d` 为特征维度。
  - 权重 `W ∈ R^{k×d}`：`k` 为输出维度（本层神经元个数）。
  - 偏置 `b ∈ R^{k×1}`。

- 线性变换与仿射映射
  - 仿射：`z = X · W^T + b`，其中 `b` 按列广播到 `m×k`。
  - 代码位置：线性层前向 `week01/src/layer.cpp:41-52`。

- 矩阵乘法的计算式
  - `C = A · B` 的元素级定义：`C_{i,j} = Σ_{t=1..n} A_{i,t} · B_{t,j}`。
  - 代码位置：`week01/src/matrix.cpp:95-114`。

## 2. 前向传播（Forward Propagation）

- 多层网络的复合函数
  - 对于两层线性+激活：
    - 第一层：`z^{(1)} = X · W^{(1)T} + b^{(1)}`, `a^{(1)} = σ^{(1)}(z^{(1)})`
    - 第二层：`z^{(2)} = a^{(1)} · W^{(2)T} + b^{(2)}`, `a^{(2)} = σ^{(2)}(z^{(2)})`
  - 更一般地：`a^{(l)} = σ^{(l)}(X^{(l)} · W^{(l)T} + b^{(l)})`，`X^{(l)} = a^{(l-1)}`。

- 实现要点
  - 逐层计算并缓存中间结果（激活/线性输出），为反向传播使用。
  - 代码位置：网络前向 `week01/src/neural_network.cpp:41-51`；线性输出索引记录 `week01/src/neural_network.cpp:45`。

## 3. 反向传播与链式法则（Backpropagation & Chain Rule）

- 链式法则核心式
  - 若 `L = L(a)`，`a = σ(z)`，`z = Wx + b`，则：
    - `∂L/∂z = (∂L/∂a) ⊙ σ'(z)`
    - `∂L/∂W = (∂L/∂z)^T · x`（批量时对样本求和）
    - `∂L/∂b = Σ_i (∂L/∂z)_i`（沿批维求和）
    - `∂L/∂x = (∂L/∂z) · W`

- 层级反向的具体实现
  - 激活反向：`grad_in = grad_out ⊙ σ'(z)`；其中 `z` 为激活的输入（线性输出）。
  - 线性层反向：
    - `grad_input = grad_output · W`
    - `grad_W = grad_output^T · last_input`
    - `grad_b = sum(grad_output, axis=0)`
  - 代码位置：激活反向 `week01/src/activation.cpp:20-27, 39-47, 63-71`；线性层反向 `week01/src/layer.cpp:63-80`。

- 缓存索引的稳健性
  - 需使用“每层线性输出在缓存中的索引”，避免假设每层都有激活。
  - 代码位置：网络反向使用记录的线性输出索引 `week01/src/neural_network.cpp:65-71`。

## 4. 激活函数（Activation Functions）

- Sigmoid
  - 定义：`σ(x) = 1 / (1 + e^{-x})`
  - 导数：`σ'(x) = σ(x) · (1 - σ(x))`
  - 数值稳定性：分支计算或裁剪输入，避免溢出。
  - 代码位置：`week01/src/activation.cpp:8-18, 20-27`。

- ReLU
  - 定义：`ReLU(x) = max(0, x)`
  - 导数：`ReLU'(x) = 1[x > 0]`
  - 代码位置：`week01/src/activation.cpp:29-47`。

- Tanh
  - 定义：`tanh(x)`；导数：`1 - tanh^2(x)`
  - 代码位置：`week01/src/activation.cpp:49-71`。

## 5. 损失函数（Loss Functions）

- MSE（回归）
  - 定义：`L = (1/2m) Σ (ŷ - y)^2`
  - 对预测的梯度：`∂L/∂ŷ = (1/m) (ŷ - y)`
  - 代码位置：`week01/src/loss.cpp:6-22, 24-40`。

- 二分类交叉熵（配合 Sigmoid）
  - 定义：`L = -(1/m) Σ [ y·log(ŷ) + (1-y)·log(1-ŷ) ]`
  - 对概率的梯度：`∂L/∂ŷ = -(1/m) [ y/ŷ - (1-y)/(1-ŷ) ]`
  - 数值稳定性：概率裁剪到 `(ε, 1-ε)`。
  - 代码位置：`week01/src/loss.cpp:42-64, 66-90`。

## 6. 梯度下降与优化器（Gradient Descent & Optimizers）

- 基本梯度下降（SGD 视角）
  - 参数更新：`θ ← θ - α · ∇_θ L`。
  - 在代码中体现为每批次累加梯度后进行一次 `update_weights(learning_rate)`。
  - 代码位置：`week01/src/layer.cpp:85-95`；网络训练中调用 `update_weights` `week01/src/neural_network.cpp:131-139`。

- Adam（自适应一阶/二阶矩估计）
  - 一阶矩：`m_t = β1 m_{t-1} + (1-β1) g_t`
  - 二阶矩：`v_t = β2 v_{t-1} + (1-β2) g_t^2`
  - 去偏：`m̂_t = m_t / (1-β1^t)`，`v̂_t = v_t / (1-β2^t)`
  - 更新：`θ ← θ - α · m̂_t / (√(v̂_t) + ε)`
  - 代码位置：`week01/src/optimizer.cpp:1-40, 21-40`（权重/偏置的 m/v 维护与更新）；应用更新 `week01/src/optimizer.cpp:31-40`；线性层参数应用 `week01/src/layer.cpp:102-109, 111-123`。

- RMSprop（仅二阶矩）
  - 累积二阶矩：`v_t = decay · v_{t-1} + (1-decay) · g_t^2`
  - 更新：`θ ← θ - α · g_t / (√(v_t) + ε)`
  - 代码位置：`week01/src/optimizer.cpp:62-98`。

## 7. 训练流程与批处理（Batch Training）

- 批次切分与打乱
  - 每个 epoch 将数据划分为大小为 `batch_size` 的批次；可选打乱样本序。
  - 代码位置：`week01/src/neural_network.cpp:95-106, 112-120`。

- 每批次过程
  - 前向：`pred = forward(X_batch)`
  - 损失与总损失累加：`loss_fn.compute(pred, y_batch)`
  - 反向：`grad = loss_fn.gradient(pred, y_batch)` → `backward(grad)`
  - 参数更新：SGD 或优化器 `step`。
  - 代码位置：`week01/src/neural_network.cpp:118-139, 163-165`。

## 8. 计算图与缓存（Computational Graph & Caching）

- 本项目的图模型：隐式顺序 DAG
  - 通过 `activations_cache_` 和 `linear_out_idx_` 保存每层线性输出与激活输出，形成一次前向的有序无环依赖。
  - 代码位置：缓存与索引的写入 `week01/src/neural_network.cpp:32-51`；反向使用索引定位激活输入 `week01/src/neural_network.cpp:65-71`。

- 与显式计算图的关系
  - 显式图（Node/Op/Graph）更适合复杂分支/合并；本项目的顺序网络足以用隐式缓存表示。

## 9. 梯度检查（Gradient Checking）

- 数值梯度
  - 用中心差分近似：`∂L/∂θ ≈ [L(θ+ε) - L(θ-ε)] / (2ε)`。
  - 对比解析梯度与数值梯度的最大/相对误差。
  - 代码位置：数值梯度/对比 `week01/src/gradient_checker.cpp:80-200`；层与激活检查接口 `week01/src/gradient_checker.h:28-66`。

- 目的
  - 有效发现反向实现错误（维度、索引、求导公式）。本项目测试全部通过，误差 ~1e-11 量级（运行日志）。

## 10. 数值稳定性与尺度控制

- Sigmoid 的稳定实现
  - 对正负区间使用等价式避免 `exp` 溢出。
  - 代码位置：`week01/src/activation.cpp:8-18`。

- 交叉熵概率裁剪
  - 将 `ŷ` 裁剪到 `(ε, 1-ε)`，避免 `log(0)` 或极端梯度。
  - 代码位置：`week01/src/loss.cpp:55-57, 79-81`。

- 批量平均的规范
  - 损失与梯度均按样本数 `m` 归一化，确保学习率含义稳定。
  - 代码位置：`week01/src/loss.cpp:21, 29-36, 63, 71-85`。

## 11. 验收与测试关联

- 单元测试
  - 矩阵：创建/加法/乘法/转置（`week01/tests/test_matrix.cpp:6-70`）。
  - 激活：Sigmoid/ReLU 前向与反向（`week01/tests/test_activation.cpp:8-49`）。
  - 损失：MSE/CE（`week01/tests/test_loss.cpp:6-37`）。
  - 线性层：前向/反向形状与非零梯度（`week01/tests/test_layer.cpp:6-37`）。

- 集成测试与示例
  - 网络端到端（XOR）：100% 准确（`week01/tests/test_neural_network.cpp:10-40`）。
  - 示例程序：XOR 与简单分类（`week01/examples/xor_example.cpp:10-69`, `week01/examples/classification_example.cpp:9-36`）。

## 12. 进一步主题（面向后续学习）

- 循环网络与 BPTT
  - 时间展开，将循环在一次前向/反向中视为有序 DAG；共享参数的梯度按步累加。

- 多分类与 Softmax-CE
  - 对多类问题使用 `softmax` 与交叉熵，需注意 `LogSumExp` 的稳定实现。

- 正则化与归一化
  - L2/L1 正则；BatchNorm/LayerNorm 的梯度推导与数值策略。

## 参考资料（建议阅读）

- Michael Nielsen，《Neural Networks and Deep Learning》，Ch1-2
- Ian Goodfellow，《Deep Learning》，Ch6 与 6.5（反向传播）
- Andrew Ng 机器学习/深度学习课程（梯度下降与神经网络基础）
- Explained.ai，《The Matrix Calculus You Need For Deep Learning》

---

使用本文件时，建议对照代码位置逐段复盘：先看定义与公式，再跳转到实现，最后通过测试与示例巩固理解。

