#include "activation.h"
#include <cmath>

// Sigmoid 实现
Matrix Sigmoid::forward(const Matrix& input) {
    last_output_ = Matrix(input.rows(), input.cols());
    for (int i = 0; i < input.rows(); ++i) {
        for (int j = 0; j < input.cols(); ++j) {
            double x = input(i, j);
            // 数值稳定性：防止 exp(-x) 溢出
            if (x > 0) {
                last_output_(i, j) = 1.0 / (1.0 + std::exp(-x));
            } else {
                double exp_x = std::exp(x);
                last_output_(i, j) = exp_x / (1.0 + exp_x);
            }
        }
    }
    return last_output_;
}

Matrix Sigmoid::backward(const Matrix& input, const Matrix& grad_output) {
    // σ'(x) = σ(x) * (1 - σ(x))
    // grad_input = grad_output * σ'(x) = grad_output * σ(x) * (1 - σ(x))
    Matrix sigmoid_derivative = last_output_.elementwise_multiply(
        Matrix(last_output_.rows(), last_output_.cols(), 1.0) - last_output_
    );
    return grad_output.elementwise_multiply(sigmoid_derivative);
}

// ReLU 实现
Matrix ReLU::forward(const Matrix& input) {
    last_input_ = input;  // 保存输入用于反向传播
    Matrix output(input.rows(), input.cols());
    for (int i = 0; i < input.rows(); ++i) {
        for (int j = 0; j < input.cols(); ++j) {
            output(i, j) = std::max(0.0, input(i, j));
        }
    }
    return output;
}

Matrix ReLU::backward(const Matrix& input, const Matrix& grad_output) {
    // ReLU'(x) = 1 if x > 0, else 0
    Matrix grad_input(input.rows(), input.cols());
    for (int i = 0; i < input.rows(); ++i) {
        for (int j = 0; j < input.cols(); ++j) {
            grad_input(i, j) = (last_input_(i, j) > 0.0) ? grad_output(i, j) : 0.0;
        }
    }
    return grad_input;
}

// Tanh 实现
Matrix Tanh::forward(const Matrix& input) {
    last_output_ = Matrix(input.rows(), input.cols());
    for (int i = 0; i < input.rows(); ++i) {
        for (int j = 0; j < input.cols(); ++j) {
            last_output_(i, j) = std::tanh(input(i, j));
        }
    }
    return last_output_;
}

Matrix Tanh::backward(const Matrix& input, const Matrix& grad_output) {
    // tanh'(x) = 1 - tanh²(x)
    Matrix tanh_derivative = Matrix(last_output_.rows(), last_output_.cols(), 1.0) - 
                             last_output_.elementwise_multiply(last_output_);
    return grad_output.elementwise_multiply(tanh_derivative);
}

