#include "../src/neural_network.h"
#include "../src/layer.h"
#include "../src/activation.h"
#include "../src/loss.h"
#include <cassert>
#include <iostream>
#include <cmath>

int main() {
    NeuralNetwork net;
    net.add_layer(std::make_shared<LinearLayer>(2, 4));
    net.add_activation(std::make_shared<Tanh>());
    net.add_layer(std::make_shared<LinearLayer>(4, 1));
    net.add_activation(std::make_shared<Sigmoid>());

    Matrix X(4, 2);
    X(0, 0) = 0.0; X(0, 1) = 0.0;
    X(1, 0) = 0.0; X(1, 1) = 1.0;
    X(2, 0) = 1.0; X(2, 1) = 0.0;
    X(3, 0) = 1.0; X(3, 1) = 1.0;

    Matrix y(4, 1);
    y(0, 0) = 0.0;
    y(1, 0) = 1.0;
    y(2, 0) = 1.0;
    y(3, 0) = 0.0;

    auto loss_fn = std::make_shared<CrossEntropyLoss>();
    auto opt = std::make_shared<AdamOptimizer>();
    net.train(X, y, loss_fn, 5000, 0.1, 4, false, opt, true);

    Matrix p = net.predict(X);
    int correct = 0;
    for (int i = 0; i < 4; ++i) {
        double pred = (p(i, 0) > 0.5) ? 1.0 : 0.0;
        if (std::abs(pred - y(i, 0)) < 0.1) correct++;
    }
    assert(correct == 4);
    std::cout << "All neural network tests passed!\n";
    return 0;
}
