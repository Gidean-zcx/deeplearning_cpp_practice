#include "layer.h"
#include <cmath>
#include <random>
#include <string>

LinearLayer::LinearLayer(int input_size, int output_size) 
    : input_size_(input_size), output_size_(output_size),
      weights_(output_size, input_size),
      bias_(output_size, 1),
      weight_grad_(output_size, input_size),
      bias_grad_(output_size, 1) {
    // 默认使用 Xavier 初始化
    xavier_init();
    bias_.zeros();  // 偏置初始化为 0
    zero_grad();
}

void LinearLayer::xavier_init() {
    // Xavier/Glorot 初始化：从 U(-sqrt(6/(fan_in+fan_out)), sqrt(6/(fan_in+fan_out))) 采样
    double limit = std::sqrt(6.0 / (input_size_ + output_size_));
    weights_.random_init(-limit, limit);
}

void LinearLayer::he_init() {
    // He 初始化：从 N(0, sqrt(2/fan_in)) 采样（适用于 ReLU）
    // 简化版本：从 U(-sqrt(2/fan_in), sqrt(2/fan_in)) 采样
    double stddev = std::sqrt(2.0 / input_size_);
    double limit = stddev * std::sqrt(3.0);  // 均匀分布的近似
    weights_.random_init(-limit, limit);
}

Matrix LinearLayer::forward(const Matrix& input) {
    // input shape: [batch_size, input_size]
    // weights shape: [output_size, input_size]
    // output = input * weights^T + bias
    // output shape: [batch_size, output_size]
    
    last_input_ = input;  // 保存输入用于反向传播
    
    // 计算 input * weights^T
    Matrix weights_t = weights_.transpose();  // [input_size, output_size]
    Matrix output = input * weights_t;  // [batch_size, output_size]
    
    // 添加偏置（广播）
    for (int i = 0; i < output.rows(); ++i) {
        for (int j = 0; j < output.cols(); ++j) {
            output(i, j) += bias_(j, 0);
        }
    }
    
    return output;
}

Matrix LinearLayer::backward(const Matrix& grad_output) {
    // grad_output shape: [batch_size, output_size]
    // 需要计算：
    //   1. grad_input = grad_output * weights^T  [batch_size, input_size]
    //   2. grad_W = grad_output^T * input     [output_size, input_size]
    //   3. grad_b = sum(grad_output, axis=0)  [output_size, 1]
    
    int batch_size = grad_output.rows();
    
    // 1. 计算输入梯度
    // 前向：output = input * weights^T
    // 反向：grad_input = grad_output * weights
    Matrix grad_input = grad_output * weights_;  // [batch_size, input_size]
    
    // 2. 计算权重梯度：grad_W = grad_output^T * input
    Matrix grad_output_t = grad_output.transpose();  // [output_size, batch_size]
    Matrix grad_W = grad_output_t * last_input_;  // [output_size, input_size]
    weight_grad_ = weight_grad_ + grad_W;
    
    // 3. 计算偏置梯度：grad_b = sum(grad_output, axis=0)
    for (int j = 0; j < output_size_; ++j) {
        double sum = 0.0;
        for (int i = 0; i < batch_size; ++i) {
            sum += grad_output(i, j);
        }
        bias_grad_(j, 0) += sum;
    }
    
    return grad_input;
}

void LinearLayer::update_weights(double learning_rate) {
    // W = W - learning_rate * grad_W
    // b = b - learning_rate * grad_b
    
    for (int i = 0; i < output_size_; ++i) {
        for (int j = 0; j < input_size_; ++j) {
            weights_(i, j) -= learning_rate * weight_grad_(i, j);
        }
        bias_(i, 0) -= learning_rate * bias_grad_(i, 0);
    }
}

void LinearLayer::zero_grad() {
    weight_grad_.zeros();
    bias_grad_.zeros();
}

void LinearLayer::apply_update(const Matrix& weight_delta, const Matrix& bias_delta) {
    for (int i = 0; i < output_size_; ++i) {
        for (int j = 0; j < input_size_; ++j) {
            weights_(i, j) += weight_delta(i, j);
        }
        bias_(i, 0) += bias_delta(i, 0);
    }
}

void LinearLayer::set_weights(const Matrix& w) {
    if (w.rows() != output_size_ || w.cols() != input_size_) {
        throw std::invalid_argument("set_weights shape mismatch");
    }
    weights_ = w;
}

void LinearLayer::set_bias(const Matrix& b) {
    if (b.rows() != output_size_ || b.cols() != 1) {
        throw std::invalid_argument("set_bias shape mismatch");
    }
    bias_ = b;
}

