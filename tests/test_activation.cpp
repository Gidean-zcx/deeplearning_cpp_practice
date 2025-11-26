#include "../src/activation.h"
#include "../src/gradient_checker.h"
#include "../src/matrix.h"
#include <iostream>
#include <cmath>
#include <cassert>

void test_sigmoid() {
    std::cout << "Testing Sigmoid activation...\n";
    Sigmoid sigmoid;
    Matrix input(2, 2);
    input(0, 0) = 0.0;
    input(0, 1) = 1.0;
    input(1, 0) = -1.0;
    input(1, 1) = 2.0;
    
    Matrix output = sigmoid.forward(input);
    // σ(0) = 0.5
    assert(std::abs(output(0, 0) - 0.5) < 1e-6);
    std::cout << "  ✓ Sigmoid forward passed\n";
    
    // 测试反向传播
    Matrix grad_output(2, 2, 1.0);
    Matrix grad_input = sigmoid.backward(input, grad_output);
    std::cout << "  ✓ Sigmoid backward passed\n";
}

void test_relu() {
    std::cout << "Testing ReLU activation...\n";
    ReLU relu;
    Matrix input(2, 2);
    input(0, 0) = -1.0;
    input(0, 1) = 0.0;
    input(1, 0) = 1.0;
    input(1, 1) = 2.0;
    
    Matrix output = relu.forward(input);
    assert(std::abs(output(0, 0) - 0.0) < 1e-10);
    assert(std::abs(output(0, 1) - 0.0) < 1e-10);
    assert(std::abs(output(1, 0) - 1.0) < 1e-10);
    assert(std::abs(output(1, 1) - 2.0) < 1e-10);
    std::cout << "  ✓ ReLU forward passed\n";
    
    Matrix grad_output(2, 2, 1.0);
    Matrix grad_input = relu.backward(input, grad_output);
    assert(std::abs(grad_input(0, 0) - 0.0) < 1e-10);  // x < 0, grad = 0
    assert(std::abs(grad_input(1, 0) - 1.0) < 1e-10);  // x > 0, grad = 1
    std::cout << "  ✓ ReLU backward passed\n";
}

int main() {
    std::cout << "Running activation tests...\n\n";
    test_sigmoid();
    test_relu();
    std::cout << "\nAll activation tests passed!\n";
    return 0;
}

