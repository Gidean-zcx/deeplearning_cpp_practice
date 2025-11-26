# 第一周项目：从零实现神经网络

本项目是第一周学习计划的工程实现，目标是不使用任何深度学习框架，仅用 C++ 实现一个完整的反向传播神经网络。

## 项目结构

```
week01/
├── src/                    # 核心源代码
│   ├── matrix.h/cpp       # 矩阵运算类
│   ├── activation.h/cpp   # 激活函数（Sigmoid, ReLU, Tanh）
│   ├── loss.h/cpp         # 损失函数（MSE, CrossEntropy）
│   ├── layer.h/cpp        # 神经网络层（LinearLayer）
│   ├── neural_network.h/cpp # 神经网络模型
│   └── gradient_checker.h/cpp # 梯度检查工具
├── tests/                  # 测试代码
│   ├── test_matrix.cpp
│   └── test_activation.cpp
├── examples/               # 示例程序
│   └── xor_example.cpp    # XOR 问题示例
├── benchmarks/            # 性能测试（可选）
├── notes/                 # 学习笔记（可选）
├── CMakeLists.txt         # CMake 构建文件
└── README.md             # 本文件
```

## 编译与运行

### 前置要求

- C++17 或更高版本的编译器（GCC 7+, Clang 5+, MSVC 2017+）
- CMake 3.10 或更高版本

### 编译步骤

```bash
# 创建构建目录
mkdir build
cd build

# 配置 CMake
cmake ..

# 编译
cmake --build .

# 在 Windows 上，也可以使用：
# cmake --build . --config Release
```

### 运行测试

```bash
# 运行矩阵测试
./test_matrix        # Linux/Mac
test_matrix.exe      # Windows

# 运行激活函数测试
./test_activation
test_activation.exe
```

### 运行示例

```bash
# XOR 问题示例
./xor_example
xor_example.exe
```

## 核心功能

### 1. Matrix 类

提供基本的矩阵运算：
- 矩阵加法、减法、乘法
- 矩阵转置
- 逐元素运算
- 标量运算

### 2. 激活函数

- **Sigmoid**: σ(x) = 1 / (1 + e^(-x))
- **ReLU**: ReLU(x) = max(0, x)
- **Tanh**: tanh(x)

所有激活函数都实现了前向传播和反向传播。

### 3. 损失函数

- **MSE Loss**: 均方误差，适用于回归问题
- **CrossEntropy Loss**: 交叉熵损失，适用于二分类问题

### 4. 神经网络层

- **LinearLayer**: 全连接层，实现 y = Wx + b
- 支持 Xavier 和 He 权重初始化
- 自动计算权重和偏置的梯度

### 5. 神经网络模型

- 支持多层网络
- 支持批量训练
- 自动管理前向传播和反向传播

### 6. 梯度检查工具

用于验证反向传播实现的正确性，通过数值梯度与解析梯度对比。

## 使用示例

### 创建简单网络

```cpp
#include "neural_network.h"
#include "layer.h"
#include "activation.h"
#include "loss.h"

int main() {
    NeuralNetwork net;
    
    // 添加层：2 -> 4 -> 1
    net.add_layer(std::make_shared<LinearLayer>(2, 4));
    net.add_activation(std::make_shared<Sigmoid>());
    net.add_layer(std::make_shared<LinearLayer>(4, 1));
    net.add_activation(std::make_shared<Sigmoid>());
    
    // 准备数据
    Matrix X(4, 2);  // 4 个样本，2 个特征
    Matrix y(4, 1);  // 4 个标签
    
    // 训练
    auto loss_fn = std::make_shared<MSELoss>();
    net.train(X, y, loss_fn, epochs=1000, learning_rate=0.1);
    
    // 预测
    Matrix predictions = net.predict(X);
    
    return 0;
}
```

## 测试

项目包含基本的单元测试，验证核心功能的正确性。建议在修改代码后运行测试确保功能正常。

## 性能优化建议

1. **编译优化**: 使用 `-O3` 优化选项
2. **矩阵乘法**: 当前使用朴素实现，可以优化为分块矩阵乘法
3. **内存布局**: 考虑使用列主序（Column-major）布局以提高缓存局部性
4. **并行化**: 可以使用 OpenMP 并行化矩阵运算

## 已知限制

1. 当前实现使用朴素矩阵乘法，性能可能不如优化的 BLAS 库
2. 不支持 GPU 加速
3. 梯度检查工具的部分功能需要进一步完善

## 下一步改进

- [ ] 添加更多测试用例
- [ ] 实现批量归一化（Batch Normalization）
- [ ] 添加 Dropout 层
- [ ] 支持更多优化器（Adam, RMSprop）
- [ ] 添加数据加载器
- [ ] 实现更完善的梯度检查

## 学习资源

- 《Neural Networks and Deep Learning》by Michael Nielsen
- 《Deep Learning》by Ian Goodfellow et al.
- Eigen 库文档: https://eigen.tuxfamily.org/

## 许可证

本项目仅用于学习目的。

