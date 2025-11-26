cmake_minimum_required(VERSION 3.10)
project(NeuralNetwork CXX)

# 设置 C++ 标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 编译选项
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3")
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g -O0")

# 包含目录
include_directories(${CMAKE_SOURCE_DIR}/src)

# 源文件
set(SOURCES
    src/matrix.cpp
    src/activation.cpp
    src/loss.cpp
    src/layer.cpp
    src/neural_network.cpp
    src/gradient_checker.cpp
    src/optimizer.cpp
)

# 创建库
add_library(nn_lib ${SOURCES})

# 测试可执行文件
add_executable(test_matrix tests/test_matrix.cpp)
target_link_libraries(test_matrix nn_lib)

add_executable(test_activation tests/test_activation.cpp)
target_link_libraries(test_activation nn_lib)

# 损失函数测试
add_executable(test_loss tests/test_loss.cpp)
target_link_libraries(test_loss nn_lib)

# 线性层测试
add_executable(test_layer tests/test_layer.cpp)
target_link_libraries(test_layer nn_lib)

# 示例程序
add_executable(xor_example examples/xor_example.cpp)
target_link_libraries(xor_example nn_lib)

add_executable(classification_example examples/classification_example.cpp)
target_link_libraries(classification_example nn_lib)

# 神经网络端到端测试
add_executable(test_neural_network tests/test_neural_network.cpp)
target_link_libraries(test_neural_network nn_lib)

# 梯度检查测试
add_executable(test_gradient_checker tests/test_gradient_checker.cpp)
target_link_libraries(test_gradient_checker nn_lib)

# 安装规则（可选）
install(TARGETS nn_lib
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

install(FILES
    src/matrix.h
    src/activation.h
    src/loss.h
    src/layer.h
    src/neural_network.h
    src/gradient_checker.h
    DESTINATION include
)

