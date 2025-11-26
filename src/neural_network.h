#ifndef NEURAL_NETWORK_H
#define NEURAL_NETWORK_H

#include "layer.h"
#include "activation.h"
#include "loss.h"
#include "optimizer.h"
#include <vector>
#include <memory>

/**
 * NeuralNetwork：神经网络模型类
 * 支持多层网络，每层可以是 LinearLayer + Activation
 */
class NeuralNetwork {
public:
    NeuralNetwork();
    ~NeuralNetwork() = default;
    
    // 添加层
    void add_layer(std::shared_ptr<Layer> layer);
    void add_activation(std::shared_ptr<Activation> activation);
    
    // 前向传播
    Matrix forward(const Matrix& input);
    
    // 反向传播
    void backward(const Matrix& grad_output);
    
    // 训练接口
    void train(const Matrix& X, const Matrix& y, 
               std::shared_ptr<LossFunction> loss_fn,
               int epochs, double learning_rate, 
               int batch_size = 1,
               bool verbose = true,
               std::shared_ptr<Optimizer> optimizer = nullptr,
               bool shuffle = false);
    
    // 预测接口
    Matrix predict(const Matrix& X);
    
    // 工具函数
    void zero_grad();
    void update_weights(double learning_rate);
    void step_optimizer(double learning_rate, std::shared_ptr<Optimizer> opt);
    
    // 获取网络信息
    int num_layers() const { return layers_.size(); }
    void print_summary() const;
    
private:
    std::vector<std::shared_ptr<Layer>> layers_;
    std::vector<std::shared_ptr<Activation>> activations_;
    std::vector<Matrix> activations_cache_;
    std::vector<int> linear_out_idx_;
    
    // 辅助函数
    void check_network_structure() const;
};

#endif // NEURAL_NETWORK_H

