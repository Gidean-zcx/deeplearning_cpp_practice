#ifndef GRADIENT_CHECKER_H
#define GRADIENT_CHECKER_H

#include "matrix.h"
#include "layer.h"
#include "activation.h"
#include <functional>
#include <cmath>

/**
 * GradientChecker：梯度检查工具
 * 用于验证反向传播实现的正确性
 */
class GradientChecker {
public:
    /**
     * 计算数值梯度
     * @param loss_fn 损失函数，接受参数矩阵，返回标量损失值
     * @param params 参数矩阵
     * @param epsilon 数值微分的步长（默认 1e-5）
     * @return 数值梯度矩阵
     */
    static Matrix numerical_gradient(
        std::function<double(const Matrix&)> loss_fn,
        const Matrix& params,
        double epsilon = 1e-5
    );
    
    /**
     * 检查梯度是否正确
     * @param analytical_grad 解析梯度（从反向传播得到）
     * @param numerical_grad 数值梯度
     * @param tolerance 允许的误差（默认 1e-5）
     * @return 是否通过检查
     */
    static bool check_gradient(
        const Matrix& analytical_grad,
        const Matrix& numerical_grad,
        double tolerance = 1e-5
    );
    
    /**
     * 检查层的梯度
     * 对 LinearLayer 的权重和偏置进行梯度检查
     */
    static bool check_layer_gradient(
        std::shared_ptr<LinearLayer> layer,
        const Matrix& input,
        const Matrix& grad_output,
        double epsilon = 1e-5,
        double tolerance = 1e-5
    );
    
    /**
     * 检查激活函数的梯度
     */
    static bool check_activation_gradient(
        std::shared_ptr<Activation> activation,
        const Matrix& input,
        const Matrix& grad_output,
        double epsilon = 1e-5,
        double tolerance = 1e-5
    );
};

#endif // GRADIENT_CHECKER_H

