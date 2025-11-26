@echo off
REM 构建脚本（Windows）

echo Creating build directory...
if not exist build mkdir build
cd build

echo Configuring CMake...
cmake ..

echo Building...
cmake --build . --config Release

echo Build complete!
echo Run tests with:
echo   build\Release\test_matrix.exe
echo   build\Release\test_activation.exe
echo Run example with:
echo   build\Release\xor_example.exe

pause

