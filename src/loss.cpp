#include "loss.h"
#include <cmath>
#include <stdexcept>
#include <string>

double MSELoss::compute(const Matrix& predictions, const Matrix& targets) {
    if (predictions.rows() != targets.rows() || predictions.cols() != targets.cols()) {
        throw std::invalid_argument("Predictions and targets must have the same shape");
    }
    
    double sum_squared_error = 0.0;
    int m = predictions.rows();
    
    for (int i = 0; i < predictions.rows(); ++i) {
        for (int j = 0; j < predictions.cols(); ++j) {
            double diff = predictions(i, j) - targets(i, j);
            sum_squared_error += diff * diff;
        }
    }
    
    return sum_squared_error / (2.0 * m);
}

Matrix MSELoss::gradient(const Matrix& predictions, const Matrix& targets) {
    if (predictions.rows() != targets.rows() || predictions.cols() != targets.cols()) {
        throw std::invalid_argument("Predictions and targets must have the same shape");
    }
    
    int m = predictions.rows();
    Matrix grad(predictions.rows(), predictions.cols());
    
    for (int i = 0; i < predictions.rows(); ++i) {
        for (int j = 0; j < predictions.cols(); ++j) {
            // ∂L/∂y_pred = (1/m) * (y_pred - y_true)
            grad(i, j) = (predictions(i, j) - targets(i, j)) / m;
        }
    }
    
    return grad;
}

double CrossEntropyLoss::compute(const Matrix& predictions, const Matrix& targets) {
    if (predictions.rows() != targets.rows() || predictions.cols() != targets.cols()) {
        throw std::invalid_argument("Predictions and targets must have the same shape");
    }
    
    double loss = 0.0;
    int m = predictions.rows();
    
    for (int i = 0; i < predictions.rows(); ++i) {
        for (int j = 0; j < predictions.cols(); ++j) {
            double y_pred = predictions(i, j);
            double y_true = targets(i, j);
            
            // 数值稳定性：限制 y_pred 的范围
            y_pred = std::max(EPSILON, std::min(1.0 - EPSILON, y_pred));
            
            // L = -[y*log(ŷ) + (1-y)*log(1-ŷ)]
            loss += -(y_true * std::log(y_pred) + (1.0 - y_true) * std::log(1.0 - y_pred));
        }
    }
    
    return loss / m;
}

Matrix CrossEntropyLoss::gradient(const Matrix& predictions, const Matrix& targets) {
    if (predictions.rows() != targets.rows() || predictions.cols() != targets.cols()) {
        throw std::invalid_argument("Predictions and targets must have the same shape");
    }
    
    int m = predictions.rows();
    Matrix grad(predictions.rows(), predictions.cols());
    
    for (int i = 0; i < predictions.rows(); ++i) {
        for (int j = 0; j < predictions.cols(); ++j) {
            double y_pred = predictions(i, j);
            double y_true = targets(i, j);
            
            // 数值稳定性
            y_pred = std::max(EPSILON, std::min(1.0 - EPSILON, y_pred));
            
            // ∂L/∂ŷ = -(1/m) * [y/ŷ - (1-y)/(1-ŷ)]
            // 简化后：-(1/m) * (y - ŷ) / [ŷ * (1-ŷ)]
            // 更简单的形式：-(1/m) * [y/ŷ - (1-y)/(1-ŷ)]
            grad(i, j) = -(y_true / y_pred - (1.0 - y_true) / (1.0 - y_pred)) / m;
        }
    }
    
    return grad;
}

