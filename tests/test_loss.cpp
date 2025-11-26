#include "../src/loss.h"
#include "../src/matrix.h"
#include <cassert>
#include <iostream>

int main() {
    std::cout << "Running loss tests...\n\n";

    {
        std::cout << "Testing MSELoss compute/gradient...\n";
        Matrix preds(2, 1);
        Matrix targets(2, 1);
        preds(0, 0) = 0.2; preds(1, 0) = 0.8;
        targets(0, 0) = 0.0; targets(1, 0) = 1.0;

        MSELoss mse;
        double loss = mse.compute(preds, targets);
        Matrix grad = mse.gradient(preds, targets);
        assert(loss > 0.0);
        assert(grad.rows() == 2 && grad.cols() == 1);
        std::cout << "  ✓ MSELoss passed\n";
    }

    {
        std::cout << "Testing CrossEntropyLoss compute/gradient...\n";
        Matrix preds(2, 1);
        Matrix targets(2, 1);
        preds(0, 0) = 0.9; preds(1, 0) = 0.1;
        targets(0, 0) = 1.0; targets(1, 0) = 0.0;

        CrossEntropyLoss ce;
        double loss = ce.compute(preds, targets);
        Matrix grad = ce.gradient(preds, targets);
        assert(loss > 0.0);
        assert(grad.rows() == 2 && grad.cols() == 1);
        std::cout << "  ✓ CrossEntropyLoss passed\n";
    }

    std::cout << "\nAll loss tests passed!\n";
    return 0;
}
