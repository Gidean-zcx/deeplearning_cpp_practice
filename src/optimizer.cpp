#include "optimizer.h"

AdamOptimizer::AdamOptimizer(double beta1, double beta2, double epsilon)
    : beta1_(beta1), beta2_(beta2), epsilon_(epsilon), t_(0) {}

void AdamOptimizer::step(const std::vector<std::shared_ptr<Layer>>& layers, double lr) {
    if (m_w_.empty()) {
        m_w_.resize(layers.size());
        v_w_.resize(layers.size());
        m_b_.resize(layers.size());
        v_b_.resize(layers.size());
        for (size_t i = 0; i < layers.size(); ++i) {
            auto lin = std::dynamic_pointer_cast<LinearLayer>(layers[i]);
            if (!lin) continue;
            m_w_[i] = Matrix(lin->get_weight_grad().rows(), lin->get_weight_grad().cols());
            v_w_[i] = Matrix(lin->get_weight_grad().rows(), lin->get_weight_grad().cols());
            m_b_[i] = Matrix(lin->get_bias_grad().rows(), lin->get_bias_grad().cols());
            v_b_[i] = Matrix(lin->get_bias_grad().rows(), lin->get_bias_grad().cols());
            m_w_[i].zeros(); v_w_[i].zeros(); m_b_[i].zeros(); v_b_[i].zeros();
        }
    }
    t_ += 1;
    for (size_t i = 0; i < layers.size(); ++i) {
        auto lin = std::dynamic_pointer_cast<LinearLayer>(layers[i]);
        if (!lin) continue;
        Matrix gw = lin->get_weight_grad();
        Matrix gb = lin->get_bias_grad();
        for (int r = 0; r < gw.rows(); ++r) {
            for (int c = 0; c < gw.cols(); ++c) {
                m_w_[i](r, c) = beta1_ * m_w_[i](r, c) + (1 - beta1_) * gw(r, c);
                v_w_[i](r, c) = beta2_ * v_w_[i](r, c) + (1 - beta2_) * gw(r, c) * gw(r, c);
            }
        }
        for (int r = 0; r < gb.rows(); ++r) {
            m_b_[i](r, 0) = beta1_ * m_b_[i](r, 0) + (1 - beta1_) * gb(r, 0);
            v_b_[i](r, 0) = beta2_ * v_b_[i](r, 0) + (1 - beta2_) * gb(r, 0) * gb(r, 0);
        }
        double b1t = 1.0 - std::pow(beta1_, t_);
        double b2t = 1.0 - std::pow(beta2_, t_);
        Matrix w_update(gw.rows(), gw.cols());
        Matrix b_update(gb.rows(), gb.cols());
        for (int r = 0; r < gw.rows(); ++r) {
            for (int c = 0; c < gw.cols(); ++c) {
                double mhat = m_w_[i](r, c) / b1t;
                double vhat = v_w_[i](r, c) / b2t;
                w_update(r, c) = -lr * mhat / (std::sqrt(vhat) + epsilon_);
            }
        }
        for (int r = 0; r < gb.rows(); ++r) {
            double mhat = m_b_[i](r, 0) / b1t;
            double vhat = v_b_[i](r, 0) / b2t;
            b_update(r, 0) = -lr * mhat / (std::sqrt(vhat) + epsilon_);
        }
        lin->apply_update(w_update, b_update);
    }
}

RMSpropOptimizer::RMSpropOptimizer(double decay, double epsilon)
    : decay_(decay), epsilon_(epsilon) {}

void RMSpropOptimizer::step(const std::vector<std::shared_ptr<Layer>>& layers, double lr) {
    if (v_w_.empty()) {
        v_w_.resize(layers.size());
        v_b_.resize(layers.size());
        for (size_t i = 0; i < layers.size(); ++i) {
            auto lin = std::dynamic_pointer_cast<LinearLayer>(layers[i]);
            if (!lin) continue;
            v_w_[i] = Matrix(lin->get_weight_grad().rows(), lin->get_weight_grad().cols());
            v_b_[i] = Matrix(lin->get_bias_grad().rows(), lin->get_bias_grad().cols());
            v_w_[i].zeros(); v_b_[i].zeros();
        }
    }
    for (size_t i = 0; i < layers.size(); ++i) {
        auto lin = std::dynamic_pointer_cast<LinearLayer>(layers[i]);
        if (!lin) continue;
        Matrix gw = lin->get_weight_grad();
        Matrix gb = lin->get_bias_grad();
        for (int r = 0; r < gw.rows(); ++r) {
            for (int c = 0; c < gw.cols(); ++c) {
                v_w_[i](r, c) = decay_ * v_w_[i](r, c) + (1 - decay_) * gw(r, c) * gw(r, c);
            }
        }
        for (int r = 0; r < gb.rows(); ++r) {
            v_b_[i](r, 0) = decay_ * v_b_[i](r, 0) + (1 - decay_) * gb(r, 0) * gb(r, 0);
        }
        Matrix w_update(gw.rows(), gw.cols());
        Matrix b_update(gb.rows(), gb.cols());
        for (int r = 0; r < gw.rows(); ++r) {
            for (int c = 0; c < gw.cols(); ++c) {
                w_update(r, c) = -lr * gw(r, c) / (std::sqrt(v_w_[i](r, c)) + epsilon_);
            }
        }
        for (int r = 0; r < gb.rows(); ++r) {
            b_update(r, 0) = -lr * gb(r, 0) / (std::sqrt(v_b_[i](r, 0)) + epsilon_);
        }
        lin->apply_update(w_update, b_update);
    }
}
