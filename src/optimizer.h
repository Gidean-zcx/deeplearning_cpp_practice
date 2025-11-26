#ifndef OPTIMIZER_H
#define OPTIMIZER_H

#include "layer.h"
#include <vector>
#include <memory>

class Optimizer {
public:
    virtual ~Optimizer() = default;
    virtual void step(const std::vector<std::shared_ptr<Layer>>& layers, double lr) = 0;
};

class AdamOptimizer : public Optimizer {
public:
    AdamOptimizer(double beta1 = 0.9, double beta2 = 0.999, double epsilon = 1e-8);
    void step(const std::vector<std::shared_ptr<Layer>>& layers, double lr) override;
private:
    double beta1_;
    double beta2_;
    double epsilon_;
    int t_;
    std::vector<Matrix> m_w_;
    std::vector<Matrix> v_w_;
    std::vector<Matrix> m_b_;
    std::vector<Matrix> v_b_;
};

class RMSpropOptimizer : public Optimizer {
public:
    RMSpropOptimizer(double decay = 0.99, double epsilon = 1e-8);
    void step(const std::vector<std::shared_ptr<Layer>>& layers, double lr) override;
private:
    double decay_;
    double epsilon_;
    std::vector<Matrix> v_w_;
    std::vector<Matrix> v_b_;
};

#endif
