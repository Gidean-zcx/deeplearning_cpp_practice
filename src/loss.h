#ifndef LOSS_H
#define LOSS_H

#include "matrix.h"
#include <memory>
#include <string>

/**
 * LossFunction 基类：定义损失函数的接口
 * 所有损失函数必须实现损失值计算和梯度计算
 */
class LossFunction {
public:
    virtual ~LossFunction() = default;
    virtual double compute(const Matrix& predictions, const Matrix& targets) = 0;
    virtual Matrix gradient(const Matrix& predictions, const Matrix& targets) = 0;
    virtual std::string name() const = 0;
};

/**
 * 均方误差损失（MSE Loss）
 * L = (1/2m) * Σ(y_pred - y_true)²
 * 梯度：∂L/∂y_pred = (1/m) * (y_pred - y_true)
 */
class MSELoss : public LossFunction {
public:
    double compute(const Matrix& predictions, const Matrix& targets) override;
    Matrix gradient(const Matrix& predictions, const Matrix& targets) override;
    std::string name() const override { return "MSE"; }
};

/**
 * 交叉熵损失（Cross-Entropy Loss）
 * 用于二分类问题
 * L = -(1/m) * Σ[y*log(ŷ) + (1-y)*log(1-ŷ)]
 * 梯度：∂L/∂ŷ = -(1/m) * [y/ŷ - (1-y)/(1-ŷ)]
 * 
 * 注意：输入 predictions 应该是经过 sigmoid 的输出（概率值）
 */
class CrossEntropyLoss : public LossFunction {
public:
    double compute(const Matrix& predictions, const Matrix& targets) override;
    Matrix gradient(const Matrix& predictions, const Matrix& targets) override;
    std::string name() const override { return "CrossEntropy"; }
    
private:
    static constexpr double EPSILON = 1e-15;  // 防止 log(0)
};

#endif // LOSS_H

