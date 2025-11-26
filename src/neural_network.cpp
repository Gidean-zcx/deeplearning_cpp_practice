#include "neural_network.h"
#include <iostream>
#include <stdexcept>
#include <algorithm>
#include <iomanip>
#include <string>

NeuralNetwork::NeuralNetwork() {
    layers_.clear();
    activations_.clear();
    activations_cache_.clear();
}

void NeuralNetwork::add_layer(std::shared_ptr<Layer> layer) {
    layers_.push_back(layer);
}

void NeuralNetwork::add_activation(std::shared_ptr<Activation> activation) {
    activations_.push_back(activation);
}

void NeuralNetwork::check_network_structure() const {
    if (layers_.empty()) {
        throw std::runtime_error("Network has no layers");
    }
    // 注意：激活函数数量可以比层数少 1（输出层可能不需要激活函数）
    if (activations_.size() > layers_.size()) {
        throw std::runtime_error("Too many activation functions");
    }
}

Matrix NeuralNetwork::forward(const Matrix& input) {
    check_network_structure();
    activations_cache_.clear();
    linear_out_idx_.clear();
    
    Matrix current = input;
    activations_cache_.push_back(current);  // 保存输入
    
    // 逐层前向传播
    for (size_t i = 0; i < layers_.size(); ++i) {
        // 线性层
        current = layers_[i]->forward(current);
        activations_cache_.push_back(current);
        linear_out_idx_.push_back(static_cast<int>(activations_cache_.size() - 1));
        
        // 激活函数（如果有）
        if (i < activations_.size()) {
            current = activations_[i]->forward(current);
            activations_cache_.push_back(current);
        }
    }
    
    return current;
}

void NeuralNetwork::backward(const Matrix& grad_output) {
    check_network_structure();
    
    Matrix current_grad = grad_output;
    
    // 反向传播：从输出层到输入层
    for (int i = layers_.size() - 1; i >= 0; --i) {
        // 激活函数的反向传播（如果有）
        if (i < static_cast<int>(activations_.size())) {
            int act_input_idx = linear_out_idx_[i];
            current_grad = activations_[i]->backward(
                activations_cache_[act_input_idx],
                current_grad
            );
        }
        
        // 线性层的反向传播
        current_grad = layers_[i]->backward(current_grad);
    }
}

void NeuralNetwork::train(const Matrix& X, const Matrix& y, 
                          std::shared_ptr<LossFunction> loss_fn,
                          int epochs, double learning_rate, 
                          int batch_size,
                          bool verbose,
                          std::shared_ptr<Optimizer> optimizer,
                          bool shuffle) {
    check_network_structure();
    
    if (X.rows() != y.rows()) {
        throw std::invalid_argument("X and y must have the same number of samples");
    }
    
    int num_samples = X.rows();
    std::vector<int> order(num_samples);
    for (int i = 0; i < num_samples; ++i) order[i] = i;
    
    for (int epoch = 0; epoch < epochs; ++epoch) {
        double total_loss = 0.0;
        if (shuffle) {
            std::random_device rd; std::mt19937 gen(rd());
            std::shuffle(order.begin(), order.end(), gen);
        }
        int num_batches = (num_samples + batch_size - 1) / batch_size;
        
        // 批量训练
        for (int batch = 0; batch < num_batches; ++batch) {
            int start_idx = batch * batch_size;
            int end_idx = std::min(start_idx + batch_size, num_samples);
            int current_batch_size = end_idx - start_idx;
            
            // 提取当前批次的数据
            Matrix X_batch(current_batch_size, X.cols());
            Matrix y_batch(current_batch_size, y.cols());
            for (int i = 0; i < current_batch_size; ++i) {
                int idx = order[start_idx + i];
                for (int j = 0; j < X.cols(); ++j) X_batch(i, j) = X(idx, j);
                for (int j = 0; j < y.cols(); ++j) y_batch(i, j) = y(idx, j);
            }
            
            // 前向传播
            Matrix predictions = forward(X_batch);
            
            // 计算损失
            double loss = loss_fn->compute(predictions, y_batch);
            total_loss += loss * current_batch_size;
            
            // 反向传播
            zero_grad();
            Matrix grad = loss_fn->gradient(predictions, y_batch);
            backward(grad);
            
            // 更新权重
            if (optimizer) {
                step_optimizer(learning_rate, optimizer);
            } else {
                update_weights(learning_rate);
            }
        }
        
        double avg_loss = total_loss / num_samples;
        
        if (verbose && (epoch % (epochs / 10 + 1) == 0 || epoch == epochs - 1)) {
            std::cout << "Epoch " << std::setw(4) << epoch 
                      << ", Loss: " << std::fixed << std::setprecision(6) << avg_loss << std::endl;
        }
    }
}

Matrix NeuralNetwork::predict(const Matrix& X) {
    return forward(X);
}

void NeuralNetwork::zero_grad() {
    for (auto& layer : layers_) {
        layer->zero_grad();
    }
}

void NeuralNetwork::update_weights(double learning_rate) {
    for (auto& layer : layers_) {
        layer->update_weights(learning_rate);
    }
}

void NeuralNetwork::step_optimizer(double learning_rate, std::shared_ptr<Optimizer> opt) {
    opt->step(layers_, learning_rate);
}

void NeuralNetwork::print_summary() const {
    std::cout << "Neural Network Summary:\n";
    std::cout << "  Number of layers: " << layers_.size() << "\n";
    std::cout << "  Number of activations: " << activations_.size() << "\n";
    for (size_t i = 0; i < layers_.size(); ++i) {
        std::cout << "  Layer " << i << ": " << layers_[i]->name();
        if (i < activations_.size()) {
            std::cout << " -> " << activations_[i]->name();
        }
        std::cout << "\n";
    }
}

