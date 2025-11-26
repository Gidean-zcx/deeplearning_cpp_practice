#ifndef LAYER_H
#define LAYER_H

#include "matrix.h"
#include <memory>
#include <string>

/**
 * Layer 基类：定义神经网络层的接口
 * 所有层必须实现前向传播、反向传播、权重更新和梯度清零
 */
class Layer {
public:
    virtual ~Layer() = default;
    virtual Matrix forward(const Matrix& input) = 0;
    virtual Matrix backward(const Matrix& grad_output) = 0;
    virtual void update_weights(double learning_rate) = 0;
    virtual void zero_grad() = 0;
    virtual std::string name() const = 0;
};

/**
 * LinearLayer：全连接层（线性变换层）
 * 实现：y = Wx + b
 * 
 * 前向传播：output = input * W^T + b
 * 反向传播：
 *   - grad_input = grad_output * W
 *   - grad_W = grad_output^T * input
 *   - grad_b = sum(grad_output, axis=0)
 */
class LinearLayer : public Layer {
public:
    LinearLayer(int input_size, int output_size);
    ~LinearLayer() = default;
    
    Matrix forward(const Matrix& input) override;
    Matrix backward(const Matrix& grad_output) override;
    void update_weights(double learning_rate) override;
    void zero_grad() override;
    std::string name() const override { return "Linear"; }
    
    // 访问器
    Matrix get_weights() const { return weights_; }
    Matrix get_bias() const { return bias_; }
    Matrix get_weight_grad() const { return weight_grad_; }
    Matrix get_bias_grad() const { return bias_grad_; }
    void apply_update(const Matrix& weight_delta, const Matrix& bias_delta);
    void set_weights(const Matrix& w);
    void set_bias(const Matrix& b);
    
    // 权重初始化
    void xavier_init();  // Xavier/Glorot 初始化
    void he_init();      // He 初始化（适用于 ReLU）
    
private:
    Matrix weights_;      // [output_size, input_size]
    Matrix bias_;         // [output_size, 1]
    Matrix weight_grad_;  // 权重梯度 [output_size, input_size]
    Matrix bias_grad_;    // 偏置梯度 [output_size, 1]
    Matrix last_input_;   // 存储前向传播的输入（用于反向传播）
    
    int input_size_;
    int output_size_;
};

#endif // LAYER_H

