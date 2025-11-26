#include "../src/matrix.h"
#include <iostream>
#include <cassert>
#include <cmath>

void test_matrix_creation() {
    std::cout << "Testing matrix creation...\n";
    Matrix m(3, 4);
    assert(m.rows() == 3);
    assert(m.cols() == 4);
    assert(m(0, 0) == 0.0);  // 应该初始化为 0
    std::cout << "  ✓ Matrix creation passed\n";
}

void test_matrix_addition() {
    std::cout << "Testing matrix addition...\n";
    Matrix a(2, 2);
    Matrix b(2, 2);
    a(0, 0) = 1.0; a(0, 1) = 2.0;
    a(1, 0) = 3.0; a(1, 1) = 4.0;
    b(0, 0) = 5.0; b(0, 1) = 6.0;
    b(1, 0) = 7.0; b(1, 1) = 8.0;
    
    Matrix c = a + b;
    assert(std::abs(c(0, 0) - 6.0) < 1e-10);
    assert(std::abs(c(0, 1) - 8.0) < 1e-10);
    assert(std::abs(c(1, 0) - 10.0) < 1e-10);
    assert(std::abs(c(1, 1) - 12.0) < 1e-10);
    std::cout << "  ✓ Matrix addition passed\n";
}

void test_matrix_multiplication() {
    std::cout << "Testing matrix multiplication...\n";
    Matrix a(2, 3);
    Matrix b(3, 2);
    a(0, 0) = 1.0; a(0, 1) = 2.0; a(0, 2) = 3.0;
    a(1, 0) = 4.0; a(1, 1) = 5.0; a(1, 2) = 6.0;
    b(0, 0) = 7.0; b(0, 1) = 8.0;
    b(1, 0) = 9.0; b(1, 1) = 10.0;
    b(2, 0) = 11.0; b(2, 1) = 12.0;
    
    Matrix c = a * b;
    // c[0,0] = 1*7 + 2*9 + 3*11 = 7 + 18 + 33 = 58
    // c[0,1] = 1*8 + 2*10 + 3*12 = 8 + 20 + 36 = 64
    // c[1,0] = 4*7 + 5*9 + 6*11 = 28 + 45 + 66 = 139
    // c[1,1] = 4*8 + 5*10 + 6*12 = 32 + 50 + 72 = 154
    assert(std::abs(c(0, 0) - 58.0) < 1e-10);
    assert(std::abs(c(0, 1) - 64.0) < 1e-10);
    assert(std::abs(c(1, 0) - 139.0) < 1e-10);
    assert(std::abs(c(1, 1) - 154.0) < 1e-10);
    std::cout << "  ✓ Matrix multiplication passed\n";
}

void test_matrix_transpose() {
    std::cout << "Testing matrix transpose...\n";
    Matrix a(2, 3);
    a(0, 0) = 1.0; a(0, 1) = 2.0; a(0, 2) = 3.0;
    a(1, 0) = 4.0; a(1, 1) = 5.0; a(1, 2) = 6.0;
    
    Matrix b = a.transpose();
    assert(b.rows() == 3);
    assert(b.cols() == 2);
    assert(std::abs(b(0, 0) - 1.0) < 1e-10);
    assert(std::abs(b(1, 0) - 2.0) < 1e-10);
    assert(std::abs(b(2, 0) - 3.0) < 1e-10);
    assert(std::abs(b(0, 1) - 4.0) < 1e-10);
    assert(std::abs(b(1, 1) - 5.0) < 1e-10);
    assert(std::abs(b(2, 1) - 6.0) < 1e-10);
    std::cout << "  ✓ Matrix transpose passed\n";
}

int main() {
    std::cout << "Running matrix tests...\n\n";
    test_matrix_creation();
    test_matrix_addition();
    test_matrix_multiplication();
    test_matrix_transpose();
    std::cout << "\nAll matrix tests passed!\n";
    return 0;
}

