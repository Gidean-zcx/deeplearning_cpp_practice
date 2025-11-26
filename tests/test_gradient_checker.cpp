#include "../src/gradient_checker.h"
#include "../src/layer.h"
#include "../src/activation.h"
#include <iostream>

int main() {
    std::cout << "Running gradient checker tests...\n\n";

    // Activation gradient check: Tanh
    {
        auto act = std::make_shared<Tanh>();
        Matrix input(3, 2);
        input.random_init(-0.5, 0.5);
        Matrix grad_out(3, 2);
        grad_out.ones();

        bool ok = GradientChecker::check_activation_gradient(act, input, grad_out, 1e-5, 1e-3);
        std::cout << "  Tanh activation gradient check: " << (ok ? "OK" : "FAIL") << "\n";
    }

    // LinearLayer gradient basic check (shape/positive path)
    {
        auto layer = std::make_shared<LinearLayer>(2, 3);
        Matrix input(4, 2);
        input.random_init(-0.3, 0.3);
        Matrix grad_out(4, 3);
        grad_out.ones();

        bool ok = GradientChecker::check_layer_gradient(layer, input, grad_out, 1e-5, 1e-3);
        std::cout << "  Linear layer gradient basic check: " << (ok ? "OK" : "FAIL") << "\n";
    }

    std::cout << "\nGradient checker tests completed.\n";
    return 0;
}
