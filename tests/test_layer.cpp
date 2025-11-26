#include "../src/layer.h"
#include "../src/matrix.h"
#include <cassert>
#include <iostream>

int main() {
    std::cout << "Running layer tests...\n\n";

    LinearLayer layer(3, 2);

    Matrix X(4, 3);
    for (int i = 0; i < X.rows(); ++i) {
        for (int j = 0; j < X.cols(); ++j) {
            X(i, j) = 0.1 * (i + 1) + 0.05 * (j + 1);
        }
    }

    Matrix out = layer.forward(X);
    assert(out.rows() == 4 && out.cols() == 2);

    Matrix G(4, 2);
    for (int i = 0; i < G.rows(); ++i) {
        for (int j = 0; j < G.cols(); ++j) {
            G(i, j) = 1.0;
        }
    }

    layer.zero_grad();
    Matrix grad_in = layer.backward(G);
    assert(grad_in.rows() == 4 && grad_in.cols() == 3);

    Matrix wgrad = layer.get_weight_grad();
    Matrix bgrad = layer.get_bias_grad();
    assert(wgrad.rows() == 2 && wgrad.cols() == 3);
    assert(bgrad.rows() == 2 && bgrad.cols() == 1);
    assert(wgrad.sum() != 0.0);
    assert(bgrad.sum() != 0.0);

    std::cout << "\nAll layer tests passed!\n";
    return 0;
}
