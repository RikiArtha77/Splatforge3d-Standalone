@echo off

title SplatForge3D build CUDA wheels

REM ========================================
REM Rebuilds wheels\*.whl (diff-gaussian-rasterization, simple-knn, fused-ssim)
REM that requirements.txt installs. Only needed when torch / Python / CUDA
REM changes. Needs CUDA Toolkit 11.8 + Visual Studio Build Tools (C++).
REM ========================================

cd /d "%~dp0.."

if not exist venv\Scripts\activate.bat (
    echo venv not found - run setup.bat first.
    pause
    exit /b 1
)

REM Load the Visual Studio C++ compiler if it is not loaded yet
where cl >nul 2>&1
if errorlevel 1 (
    for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -property installationPath`) do set "VSDIR=%%i"
)
if defined VSDIR call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul

call venv\Scripts\activate
python -m pip install setuptools wheel ninja

set DISTUTILS_USE_SDK=1
if exist wheels rmdir /s /q wheels
pip wheel --no-build-isolation --no-deps -w wheels ^
    tools\gaussian\submodules\diff-gaussian-rasterization ^
    tools\gaussian\submodules\simple-knn ^
    tools\gaussian\submodules\fused-ssim
if errorlevel 1 (
    echo.
    echo BUILD FAILED - see the error above.
    pause
    exit /b 1
)

pip install --force-reinstall --no-deps --find-links wheels diff-gaussian-rasterization simple-knn fused-ssim
echo.
echo Wheels rebuilt in wheels\
pause
