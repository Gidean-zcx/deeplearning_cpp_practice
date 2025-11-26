#include "../src/neural_network.h"
#include "../src/layer.h"
#include "../src/activation.h"
#include "../src/loss.h"
#include "../src/optimizer.h"
#include <iostream>
#include <memory>
#include <iomanip>

int main() {
    std::cout << "=== XOR Problem Example ===\n\n";
    
    // 创建网络：2 -> 4 -> 1
    NeuralNetwork net;
    net.add_layer(std::make_shared<LinearLayer>(2, 4));
    net.add_activation(std::make_shared<Tanh>());
    net.add_layer(std::make_shared<LinearLayer>(4, 1));
    net.add_activation(std::make_shared<Sigmoid>());
    
    net.print_summary();
    std::cout << "\n";
    
    // XOR 数据集
    // 输入：4 个样本，每个样本 2 个特征
    Matrix X(4, 2);
    X(0, 0) = 0.0; X(0, 1) = 0.0;  // 0 XOR 0 = 0
    X(1, 0) = 0.0; X(1, 1) = 1.0;  // 0 XOR 1 = 1
    X(2, 0) = 1.0; X(2, 1) = 0.0;  // 1 XOR 0 = 1
    X(3, 0) = 1.0; X(3, 1) = 1.0;  // 1 XOR 1 = 0
    
    // 标签：4 个样本，每个样本 1 个输出
    Matrix y(4, 1);
    y(0, 0) = 0.0;
    y(1, 0) = 1.0;
    y(2, 0) = 1.0;
    y(3, 0) = 0.0;
    
    std::cout << "Training data:\n";
    std::cout << "  Input shape: (" << X.rows() << ", " << X.cols() << ")\n";
    std::cout << "  Output shape: (" << y.rows() << ", " << y.cols() << ")\n\n";
    
    // 训练
    auto loss_fn = std::make_shared<CrossEntropyLoss>();
    std::cout << "Training...\n";
    auto opt = std::make_shared<AdamOptimizer>();
    net.train(X, y, loss_fn, 10000, 0.1, 4, true, opt);
    
    // 预测
    std::cout << "\nPredictions:\n";
    Matrix predictions = net.predict(X);
    
    std::cout << std::fixed << std::setprecision(4);
    for (int i = 0; i < 4; ++i) {
        std::cout << "  Input: [" << X(i, 0) << ", " << X(i, 1) << "]";
        std::cout << "  Target: " << y(i, 0);
        std::cout << "  Prediction: " << predictions(i, 0);
        std::cout << "  Error: " << std::abs(predictions(i, 0) - y(i, 0)) << "\n";
    }
    
    // 计算准确率（阈值 0.5）
    int correct = 0;
    for (int i = 0; i < 4; ++i) {
        double pred = (predictions(i, 0) > 0.5) ? 1.0 : 0.0;
        if (std::abs(pred - y(i, 0)) < 0.1) {
            correct++;
        }
    }
    std::cout << "\nAccuracy: " << (100.0 * correct / 4) << "%\n";
    
    return 0;
}

