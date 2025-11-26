# 快速开始指南

## 第一步：检查环境

确保已安装：
- C++ 编译器（GCC 7+, Clang 5+, 或 MSVC 2017+）
- CMake 3.10+

检查方法：
```bash
# Linux/Mac
g++ --version
cmake --version

# Windows
cl
cmake --version
```

## 第二步：编译项目

### Windows
```cmd
# 方法 1：使用批处理脚本
build.bat

# 方法 2：手动编译
mkdir build
cd build
cmake ..
cmake --build . --config Release
```

### Linux/Mac
```bash
# 方法 1：使用脚本
chmod +x build.sh
./build.sh

# 方法 2：手动编译
mkdir build
cd build
cmake ..
make -j$(nproc)
```

## 第三步：运行测试

### Windows
```cmd
cd build\Release
test_matrix.exe
test_activation.exe
```

### Linux/Mac
```bash
cd build
./test_matrix
./test_activation
```

## 第四步：运行示例

### XOR 问题示例
```bash
# Windows
cd build\Release
xor_example.exe

# Linux/Mac
cd build
./xor_example
```

预期输出：
- 训练过程会显示每个 epoch 的损失值
- 最终会显示对 4 个 XOR 样本的预测结果
- 准确率应该达到 100%

## 常见问题

### 1. CMake 找不到编译器
**解决方案**：
- Windows: 确保安装了 Visual Studio 或 MinGW
- Linux: 安装 `build-essential`: `sudo apt-get install build-essential`
- Mac: 安装 Xcode Command Line Tools: `xcode-select --install`

### 2. 编译错误：找不到头文件
**解决方案**：确保在 `build` 目录中运行 cmake，而不是在项目根目录

### 3. 运行时错误：段错误（Segmentation Fault）
**解决方案**：
- 检查矩阵索引是否越界
- 使用调试模式编译：`cmake -DCMAKE_BUILD_TYPE=Debug ..`
- 使用 GDB 调试：`gdb ./test_matrix`

### 4. 训练不收敛
**解决方案**：
- 尝试调整学习率（0.01, 0.1, 0.5, 1.0）
- 检查权重初始化是否正确
- 增加训练轮数（epochs）
- 检查损失函数和梯度的实现

## 下一步

1. 阅读 `README.md` 了解项目结构
2. 阅读 `week01.md` 了解学习计划
3. 修改代码，尝试不同的网络结构
4. 实现梯度检查，验证反向传播的正确性
5. 尝试解决更复杂的问题（如分类任务）

## 获取帮助

如果遇到问题：
1. 检查代码中的注释
2. 查看 `week01.md` 中的常见问题部分
3. 使用调试器逐步执行代码
4. 对比参考实现（如 tiny-dnn）

