#include "matrix.h"
#include <cstring>
#include <stdexcept>
#include <iomanip>
#include <string>

Matrix::Matrix() : rows_(0), cols_(0), data_(nullptr) {}

Matrix::Matrix(int rows, int cols) : rows_(rows), cols_(cols) {
    if (rows <= 0 || cols <= 0) {
        throw std::invalid_argument("Matrix dimensions must be positive");
    }
    data_ = new double[rows * cols];
    zeros();
}

Matrix::Matrix(int rows, int cols, double value) : rows_(rows), cols_(cols) {
    if (rows <= 0 || cols <= 0) {
        throw std::invalid_argument("Matrix dimensions must be positive");
    }
    data_ = new double[rows * cols];
    fill(value);
}

Matrix::Matrix(const Matrix& other) : rows_(other.rows_), cols_(other.cols_) {
    data_ = new double[rows_ * cols_];
    std::memcpy(data_, other.data_, rows_ * cols_ * sizeof(double));
}

Matrix& Matrix::operator=(const Matrix& other) {
    if (this != &other) {
        if (rows_ != other.rows_ || cols_ != other.cols_) {
            delete[] data_;
            rows_ = other.rows_;
            cols_ = other.cols_;
            data_ = new double[rows_ * cols_];
        }
        std::memcpy(data_, other.data_, rows_ * cols_ * sizeof(double));
    }
    return *this;
}

Matrix::~Matrix() {
    delete[] data_;
}

void Matrix::check_dimensions(const Matrix& other, const char* op) const {
    if (rows_ != other.rows_ || cols_ != other.cols_) {
        throw std::invalid_argument(
            std::string("Matrix dimension mismatch in ") + op + 
            ": (" + std::to_string(rows_) + ", " + std::to_string(cols_) + ") vs " +
            "(" + std::to_string(other.rows_) + ", " + std::to_string(other.cols_) + ")"
        );
    }
}

void Matrix::check_index(int i, int j) const {
    if (i < 0 || i >= rows_ || j < 0 || j >= cols_) {
        throw std::out_of_range(
            "Matrix index out of range: (" + std::to_string(i) + ", " + 
            std::to_string(j) + ") for matrix of size (" + 
            std::to_string(rows_) + ", " + std::to_string(cols_) + ")"
        );
    }
}

double& Matrix::operator()(int i, int j) {
    check_index(i, j);
    return data_[i * cols_ + j];
}

const double& Matrix::operator()(int i, int j) const {
    check_index(i, j);
    return data_[i * cols_ + j];
}

Matrix Matrix::operator+(const Matrix& other) const {
    check_dimensions(other, "addition");
    Matrix result(rows_, cols_);
    for (int i = 0; i < rows_ * cols_; ++i) {
        result.data_[i] = data_[i] + other.data_[i];
    }
    return result;
}

Matrix Matrix::operator-(const Matrix& other) const {
    check_dimensions(other, "subtraction");
    Matrix result(rows_, cols_);
    for (int i = 0; i < rows_ * cols_; ++i) {
        result.data_[i] = data_[i] - other.data_[i];
    }
    return result;
}

Matrix Matrix::operator*(const Matrix& other) const {
    if (cols_ != other.rows_) {
        throw std::invalid_argument(
            "Matrix multiplication dimension mismatch: (" +
            std::to_string(rows_) + ", " + std::to_string(cols_) + ") * (" +
            std::to_string(other.rows_) + ", " + std::to_string(other.cols_) + ")"
        );
    }
    Matrix result(rows_, other.cols_);
    for (int i = 0; i < rows_; ++i) {
        for (int j = 0; j < other.cols_; ++j) {
            double sum = 0.0;
            for (int k = 0; k < cols_; ++k) {
                sum += (*this)(i, k) * other(k, j);
            }
            result(i, j) = sum;
        }
    }
    return result;
}

Matrix Matrix::operator*(double scalar) const {
    Matrix result(rows_, cols_);
    for (int i = 0; i < rows_ * cols_; ++i) {
        result.data_[i] = data_[i] * scalar;
    }
    return result;
}

Matrix operator*(double scalar, const Matrix& m) {
    return m * scalar;
}

Matrix Matrix::transpose() const {
    Matrix result(cols_, rows_);
    for (int i = 0; i < rows_; ++i) {
        for (int j = 0; j < cols_; ++j) {
            result(j, i) = (*this)(i, j);
        }
    }
    return result;
}

Matrix Matrix::elementwise_multiply(const Matrix& other) const {
    check_dimensions(other, "elementwise multiply");
    Matrix result(rows_, cols_);
    for (int i = 0; i < rows_ * cols_; ++i) {
        result.data_[i] = data_[i] * other.data_[i];
    }
    return result;
}

Matrix Matrix::elementwise_divide(const Matrix& other) const {
    check_dimensions(other, "elementwise divide");
    Matrix result(rows_, cols_);
    for (int i = 0; i < rows_ * cols_; ++i) {
        if (other.data_[i] == 0.0) {
            throw std::runtime_error("Division by zero in elementwise divide");
        }
        result.data_[i] = data_[i] / other.data_[i];
    }
    return result;
}

Matrix Matrix::apply(double (*func)(double)) const {
    Matrix result(rows_, cols_);
    for (int i = 0; i < rows_ * cols_; ++i) {
        result.data_[i] = func(data_[i]);
    }
    return result;
}

Matrix Matrix::apply_derivative(double (*func)(double), const Matrix& input) const {
    check_dimensions(input, "apply_derivative");
    Matrix result(rows_, cols_);
    for (int i = 0; i < rows_ * cols_; ++i) {
        result.data_[i] = func(input.data_[i]);
    }
    return result;
}

void Matrix::random_init(double min, double max) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<double> dis(min, max);
    for (int i = 0; i < rows_ * cols_; ++i) {
        data_[i] = dis(gen);
    }
}

void Matrix::zeros() {
    std::memset(data_, 0, rows_ * cols_ * sizeof(double));
}

void Matrix::ones() {
    fill(1.0);
}

void Matrix::fill(double value) {
    for (int i = 0; i < rows_ * cols_; ++i) {
        data_[i] = value;
    }
}

void Matrix::print() const {
    std::cout << "Matrix(" << rows_ << ", " << cols_ << "):\n";
    for (int i = 0; i < rows_; ++i) {
        for (int j = 0; j < cols_; ++j) {
            std::cout << std::setw(10) << std::setprecision(6) << (*this)(i, j) << " ";
        }
        std::cout << "\n";
    }
}

void Matrix::print_shape() const {
    std::cout << "(" << rows_ << ", " << cols_ << ")\n";
}

double Matrix::sum() const {
    double s = 0.0;
    for (int i = 0; i < rows_ * cols_; ++i) {
        s += data_[i];
    }
    return s;
}

double Matrix::mean() const {
    return sum() / (rows_ * cols_);
}

Matrix Matrix::sum_along_axis(int axis) const {
    if (axis == 0) {
        // 按列求和，结果形状为 (1, cols_)
        Matrix result(1, cols_);
        for (int j = 0; j < cols_; ++j) {
            double s = 0.0;
            for (int i = 0; i < rows_; ++i) {
                s += (*this)(i, j);
            }
            result(0, j) = s;
        }
        return result;
    } else if (axis == 1) {
        // 按行求和，结果形状为 (rows_, 1)
        Matrix result(rows_, 1);
        for (int i = 0; i < rows_; ++i) {
            double s = 0.0;
            for (int j = 0; j < cols_; ++j) {
                s += (*this)(i, j);
            }
            result(i, 0) = s;
        }
        return result;
    } else {
        throw std::invalid_argument("Axis must be 0 or 1");
    }
}

