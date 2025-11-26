#include "gradient_checker.h"
#include <iostream>
#include <iomanip>

Matrix GradientChecker::numerical_gradient(
    std::function<double(const Matrix&)> loss_fn,
    const Matrix& params,
    double epsilon) {
    
    Matrix grad(params.rows(), params.cols());
    
    for (int i = 0; i < params.rows(); ++i) {
        for (int j = 0; j < params.cols(); ++j) {
            // 计算 f(x + epsilon) - f(x - epsilon) / (2 * epsilon)
            Matrix params_plus = params;
            params_plus(i, j) += epsilon;
            double loss_plus = loss_fn(params_plus);
            
            Matrix params_minus = params;
            params_minus(i, j) -= epsilon;
            double loss_minus = loss_fn(params_minus);
            
            grad(i, j) = (loss_plus - loss_minus) / (2.0 * epsilon);
        }
    }
    
    return grad;
}

bool GradientChecker::check_gradient(
    const Matrix& analytical_grad,
    const Matrix& numerical_grad,
    double tolerance) {
    
    if (analytical_grad.rows() != numerical_grad.rows() || 
        analytical_grad.cols() != numerical_grad.cols()) {
        std::cerr << "Gradient shape mismatch!\n";
        return false;
    }
    
    double max_diff = 0.0;
    double max_relative_diff = 0.0;
    int error_count = 0;
    
    for (int i = 0; i < analytical_grad.rows(); ++i) {
        for (int j = 0; j < analytical_grad.cols(); ++j) {
            double analytical = analytical_grad(i, j);
            double numerical = numerical_grad(i, j);
            double diff = std::abs(analytical - numerical);
            double relative_diff = 0.0;
            
            if (std::abs(numerical) > 1e-10) {
                relative_diff = diff / std::abs(numerical);
            } else if (std::abs(analytical) > 1e-10) {
                relative_diff = diff / std::abs(analytical);
            } else {
                relative_diff = diff;  // 两者都很小，使用绝对误差
            }
            
            max_diff = std::max(max_diff, diff);
            max_relative_diff = std::max(max_relative_diff, relative_diff);
            
            if (diff > tolerance && relative_diff > tolerance) {
                error_count++;
                if (error_count <= 5) {  // 只打印前 5 个错误
                    std::cerr << "Gradient mismatch at (" << i << ", " << j << "): "
                              << "analytical=" << analytical 
                              << ", numerical=" << numerical
                              << ", diff=" << diff 
                              << ", relative_diff=" << relative_diff << "\n";
                }
            }
        }
    }
    
    if (error_count > 0) {
        std::cerr << "Total errors: " << error_count << "/" 
                  << (analytical_grad.rows() * analytical_grad.cols()) << "\n";
        std::cerr << "Max absolute diff: " << max_diff << "\n";
        std::cerr << "Max relative diff: " << max_relative_diff << "\n";
        return false;
    }
    
    std::cout << "Gradient check passed! Max diff: " << max_diff 
              << ", Max relative diff: " << max_relative_diff << "\n";
    return true;
}

bool GradientChecker::check_layer_gradient(
    std::shared_ptr<LinearLayer> layer,
    const Matrix& input,
    const Matrix& grad_output,
    double epsilon,
    double tolerance) {
    // 保存原始权重和偏置
    Matrix original_weights = layer->get_weights();
    Matrix original_bias = layer->get_bias();

    // 计算解析梯度
    layer->zero_grad();
    Matrix out = layer->forward(input);
    layer->backward(grad_output);
    Matrix analytical_weight_grad = layer->get_weight_grad();
    Matrix analytical_bias_grad = layer->get_bias_grad();

    // 数值梯度：权重
    Matrix numerical_weight_grad(analytical_weight_grad.rows(), analytical_weight_grad.cols());
    for (int r = 0; r < original_weights.rows(); ++r) {
        for (int c = 0; c < original_weights.cols(); ++c) {
            Matrix w_plus = original_weights;
            w_plus(r, c) += epsilon;
            layer->set_weights(w_plus);
            Matrix out_plus = layer->forward(input);

            Matrix w_minus = original_weights;
            w_minus(r, c) -= epsilon;
            layer->set_weights(w_minus);
            Matrix out_minus = layer->forward(input);

            double loss_plus = 0.0, loss_minus = 0.0;
            for (int i = 0; i < out_plus.rows(); ++i) {
                for (int j = 0; j < out_plus.cols(); ++j) {
                    loss_plus += out_plus(i, j) * grad_output(i, j);
                    loss_minus += out_minus(i, j) * grad_output(i, j);
                }
            }
            numerical_weight_grad(r, c) = (loss_plus - loss_minus) / (2.0 * epsilon);
        }
    }

    // 数值梯度：偏置
    Matrix numerical_bias_grad(analytical_bias_grad.rows(), analytical_bias_grad.cols());
    for (int r = 0; r < original_bias.rows(); ++r) {
        Matrix b_plus = original_bias;
        b_plus(r, 0) += epsilon;
        layer->set_bias(b_plus);
        Matrix out_plus = layer->forward(input);

        Matrix b_minus = original_bias;
        b_minus(r, 0) -= epsilon;
        layer->set_bias(b_minus);
        Matrix out_minus = layer->forward(input);

        double loss_plus = 0.0, loss_minus = 0.0;
        for (int i = 0; i < out_plus.rows(); ++i) {
            for (int j = 0; j < out_plus.cols(); ++j) {
                loss_plus += out_plus(i, j) * grad_output(i, j);
                loss_minus += out_minus(i, j) * grad_output(i, j);
            }
        }
        numerical_bias_grad(r, 0) = (loss_plus - loss_minus) / (2.0 * epsilon);
    }

    // 恢复原始参数
    layer->set_weights(original_weights);
    layer->set_bias(original_bias);

    // 对比
    bool ok_w = check_gradient(analytical_weight_grad, numerical_weight_grad, tolerance);
    bool ok_b = check_gradient(analytical_bias_grad, numerical_bias_grad, tolerance);

    std::cout << "Checking layer gradient...\n";
    std::cout << "  Weight grad shape: (" << analytical_weight_grad.rows()
              << ", " << analytical_weight_grad.cols() << ")\n";
    std::cout << "  Bias grad shape: (" << analytical_bias_grad.rows()
              << ", " << analytical_bias_grad.cols() << ")\n";

    return ok_w && ok_b;
}

bool GradientChecker::check_activation_gradient(
    std::shared_ptr<Activation> activation,
    const Matrix& input,
    const Matrix& grad_output,
    double epsilon,
    double tolerance) {
    
    // 前向传播
    Matrix output = activation->forward(input);
    
    // 反向传播
    Matrix analytical_grad = activation->backward(input, grad_output);
    
    // 数值梯度计算
    auto loss_fn = [&](const Matrix& x) -> double {
        Matrix out = activation->forward(x);
        double loss = 0.0;
        for (int i = 0; i < out.rows(); ++i) {
            for (int j = 0; j < out.cols(); ++j) {
                loss += out(i, j) * grad_output(i, j);
            }
        }
        return loss;
    };
    
    Matrix numerical_grad = numerical_gradient(loss_fn, input, epsilon);
    
    return check_gradient(analytical_grad, numerical_grad, tolerance);
}

