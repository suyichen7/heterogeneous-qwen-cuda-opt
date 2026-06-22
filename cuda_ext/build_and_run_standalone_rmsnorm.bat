@echo off
setlocal

cd /d "%~dp0"

set CUDA_BIN=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin
set OUT_DIR=..\outputs\standalone
set EXE=%OUT_DIR%\standalone_rmsnorm.exe

if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"

echo [1/2] Compiling standalone CUDA RMSNorm benchmark...
"%CUDA_BIN%\nvcc.exe" -O3 --use_fast_math -arch=sm_89 standalone_rmsnorm.cu -o "%EXE%"
if errorlevel 1 (
  echo.
  echo Compile failed. Make sure this is running inside x64 Native Tools Command Prompt for VS 2022.
  exit /b 1
)

echo.
echo [2/2] Running benchmark...
"%EXE%" 512 1536 200

endlocal

