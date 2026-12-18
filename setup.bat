@echo off

title SplatForge3D DEVELOPER SETUP

echo ========================================
echo SplatForge3D developer setup (no conda)
echo ========================================
echo Requirements: Python 3.10, git
echo Normal mode also needs: NVIDIA GPU + driver, CUDA Toolkit 11.8,
echo Visual Studio 2019/2022 Build Tools (C++)
echo Without them only the slow (CPU) mode will be available.
echo.

REM =========================
REM CHECK PYTHON 3.10
REM =========================
py -3.10 --version >nul 2>&1
if errorlevel 1 (
    echo Python 3.10 not found! Install it from python.org
    pause
    exit /b 1
)

REM =========================
REM CREATE VENV
REM =========================
if not exist venv (
    py -3.10 -m venv venv
)

call venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel ninja

REM =========================
REM INSTALL PYTHON DEPENDENCIES
REM =========================
pip install -r requirements.txt
if errorlevel 1 goto :error

REM =========================
REM CLONE GAUSSIAN (WITH SUBMODULES)
REM =========================
if not exist tools\gaussian\train.py (
    git clone --recursive https://github.com/graphdeco-inria/gaussian-splatting tools\gaussian
    if errorlevel 1 goto :error
)

if not exist tools\gaussian\submodules\diff-gaussian-rasterization\setup.py (
    git -C tools\gaussian submodule update --init --recursive
    if errorlevel 1 goto :error
)

REM =========================
REM BUILD CUDA EXTENSIONS
REM (the gaussian repo itself is not a pip package, only its submodules are)
REM Only used by normal mode: skip them on a computer that cannot build them
REM Normally they already came prebuilt from wheels\ via requirements.txt
REM =========================
python -c "import torch, diff_gaussian_rasterization, simple_knn._C, fused_ssim" >nul 2>&1
if not errorlevel 1 (
    echo CUDA extensions already installed from wheels\ - no compile needed.
    goto :done
)

where nvidia-smi >nul 2>&1
if errorlevel 1 goto :cpu_only
if not defined CUDA_PATH goto :cpu_only

set DISTUTILS_USE_SDK=1
pip install --no-build-isolation tools\gaussian\submodules\diff-gaussian-rasterization
if errorlevel 1 goto :error
pip install --no-build-isolation tools\gaussian\submodules\simple-knn
if errorlevel 1 goto :error
pip install --no-build-isolation tools\gaussian\submodules\fused-ssim
if errorlevel 1 goto :error

python -c "import torch, diff_gaussian_rasterization, simple_knn._C, fused_ssim; print('CUDA available:', torch.cuda.is_available())"
if errorlevel 1 goto :error
goto :done

:cpu_only
echo.
echo NVIDIA GPU or CUDA Toolkit not found: skipping the CUDA extensions.
echo The app will only offer the slow (CPU) mode.
python -c "import torch, plyfile, PyQt6; print('PyTorch', torch.__version__, 'ready for CPU')"
if errorlevel 1 goto :error

:done
echo.
echo ========================================
echo SETUP COMPLETE - start the app with run.bat
echo ========================================
pause
exit /b 0

:error
echo.
echo ========================================
echo SETUP FAILED - see the error above.
echo If a CUDA extension failed: run this from the
echo "x64 Native Tools Command Prompt for VS" and check CUDA 11.8.
echo ========================================
pause
exit /b 1
