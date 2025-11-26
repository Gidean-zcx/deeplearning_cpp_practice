#ifndef ACTIVATION_H
#define ACTIVATION_H

#include "matrix.h"
#include <memory>
#include <string>

/**
 * Activation 基类：定义激活函数的接口
 * 所有激活函数必须实现前向传播和反向传播
 */
class Activation {
public:
    virtual ~Activation() = default;
    virtual Matrix forward(const Matrix& input) = 0;
    virtual Matrix backward(const Matrix& input, const Matrix& grad_output) = 0;
    virtual std::string name() const = 0;
};

/**
 * Sigmoid 激活函数：σ(x) = 1 / (1 + e^(-x))
 * 导数：σ'(x) = σ(x) * (1 - σ(x))
 */
class Sigmoid : public Activation {
public:
    Matrix forward(const Matrix& input) override;
    Matrix backward(const Matrix& input, const Matrix& grad_output) override;
    std::string name() const override { return "Sigmoid"; }
    
private:
    Matrix last_output_;  // 存储前向传播的输出，用于反向传播
};

/**
 * ReLU 激活函数：ReLU(x) = max(0, x)
 * 导数：ReLU'(x) = 1 if x > 0, else 0
 */
class ReLU : public Activation {
public:
    Matrix forward(const Matrix& input) override;
    Matrix backward(const Matrix& input, const Matrix& grad_output) override;
    std::string name() const override { return "ReLU"; }
    
private:
    Matrix last_input_;  // 存储前向传播的输入，用于反向传播
};

/**
 * Tanh 激活函数：tanh(x) = (e^x - e^(-x)) / (e^x + e^(-x))
 * 导数：tanh'(x) = 1 - tanh²(x)
 */
class Tanh : public Activation {
public:
    Matrix forward(const Matrix& input) override;
    Matrix backward(const Matrix& input, const Matrix& grad_output) override;
    std::string name() const override { return "Tanh"; }
    
private:
    Matrix last_output_;  // 存储前向传播的输出，用于反向传播
};

#endif // ACTIVATION_H

