#ifndef MATRIX_H
#define MATRIX_H

#include <cstddef>
#include <iostream>
#include <random>
#include <cmath>

/**
 * Matrix 类：实现基本的矩阵运算
 * 支持矩阵加法、乘法、转置、逐元素运算等
 */
class Matrix {
public:
    // 构造函数
    Matrix();
    Matrix(int rows, int cols);
    Matrix(int rows, int cols, double value);  // 用指定值初始化
    Matrix(const Matrix& other);  // 拷贝构造
    Matrix& operator=(const Matrix& other);  // 赋值运算符
    ~Matrix();
    
    // 基本运算
    Matrix operator+(const Matrix& other) const;
    Matrix operator-(const Matrix& other) const;
    Matrix operator*(const Matrix& other) const;  // 矩阵乘法
    Matrix operator*(double scalar) const;  // 标量乘法
    friend Matrix operator*(double scalar, const Matrix& m);  // 标量左乘
    Matrix transpose() const;
    
    // 逐元素运算
    Matrix elementwise_multiply(const Matrix& other) const;
    Matrix elementwise_divide(const Matrix& other) const;
    Matrix apply(double (*func)(double)) const;  // 应用函数（如激活函数）
    Matrix apply_derivative(double (*func)(double), const Matrix& input) const;  // 应用导数
    
    // 访问器
    double& operator()(int i, int j);
    const double& operator()(int i, int j) const;
    
    // 工具函数
    void random_init(double min = -0.5, double max = 0.5);
    void zeros();
    void ones();
    void fill(double value);
    int rows() const { return rows_; }
    int cols() const { return cols_; }
    size_t size() const { return rows_ * cols_; }
    
    // 打印函数
    void print() const;
    void print_shape() const;
    
    // 统计函数
    double sum() const;
    double mean() const;
    Matrix sum_along_axis(int axis) const;  // axis=0: 按列求和, axis=1: 按行求和
    
private:
    int rows_, cols_;
    double* data_;
    
    // 辅助函数
    void check_dimensions(const Matrix& other, const char* op) const;
    void check_index(int i, int j) const;
};

#endif // MATRIX_H

