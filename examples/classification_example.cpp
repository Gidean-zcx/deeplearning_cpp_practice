#include "../src/neural_network.h"
#include "../src/layer.h"
#include "../src/activation.h"
#include "../src/loss.h"
#include "../src/optimizer.h"
#include <iostream>
#include <memory>

int main() {
    NeuralNetwork net;
    net.add_layer(std::make_shared<LinearLayer>(2, 8));
    net.add_activation(std::make_shared<Tanh>());
    net.add_layer(std::make_shared<LinearLayer>(8, 1));
    net.add_activation(std::make_shared<Sigmoid>());

    Matrix X(8, 2);
    Matrix y(8, 1);
    for (int i = 0; i < 8; ++i) {
        double x = (i < 4) ? 0.2 : 0.8;
        double yv = (i % 2 == 0) ? 0.2 : 0.8;
        X(i, 0) = x; X(i, 1) = yv;
        y(i, 0) = (i < 4) ? 0.0 : 1.0;
    }

    auto loss_fn = std::make_shared<CrossEntropyLoss>();
    auto opt = std::make_shared<AdamOptimizer>();
    net.train(X, y, loss_fn, 5000, 0.05, 4, true, opt, true);

    Matrix p = net.predict(X);
    int correct = 0;
    for (int i = 0; i < 8; ++i) {
        double pred = (p(i, 0) > 0.5) ? 1.0 : 0.0;
        if (std::abs(pred - y(i, 0)) < 0.1) correct++;
    }
    std::cout << "Accuracy: " << (100.0 * correct / 8) << "%\n";
    return 0;
}
