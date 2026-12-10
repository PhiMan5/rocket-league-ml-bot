@echo off
REM One-time setup: creates .venv with Python 3.12 and installs everything.
cd /d "%~dp0\.."

where py >nul 2>nul || (echo Python launcher "py" not found. Install Python 3.12 from https://www.python.org/downloads/ & pause & exit /b 1)
py -3.12 --version >nul 2>nul || (echo Python 3.12 is required ^(rlgym-rlbot does not support 3.13 yet^). Install it from https://www.python.org/downloads/ & pause & exit /b 1)

if not exist .venv (
    echo Creating virtual environment...
    py -3.12 -m venv .venv || (pause & exit /b 1)
)
set PY=.venv\Scripts\python.exe
%PY% -m pip install --upgrade pip

echo.
echo Installing PyTorch with CUDA (for your NVIDIA GPU)...
%PY% -m pip install torch --index-url https://download.pytorch.org/whl/cu126 || (
    echo CUDA build failed, trying CUDA 13.0...
    %PY% -m pip install torch --index-url https://download.pytorch.org/whl/cu130 || (
        echo Falling back to the CPU build of PyTorch.
        %PY% -m pip install torch
    )
)

echo.
echo Installing RLGym, RocketSim, rlgym-ppo, RLBot...
%PY% -m pip install -r requirements.txt || (pause & exit /b 1)

echo.
%PY% -c "import torch; print('PyTorch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT FOUND (training will use the CPU)')"
echo.
echo Setup complete. Next: scripts\dashboard.bat, then scripts\train.bat
pause
