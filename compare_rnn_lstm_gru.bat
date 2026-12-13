@echo off
REM ============================================================
REM 一键运行 compare_rnn_lstm_gru.py (自动使用 DSAC2.0 环境)
REM 双击运行，或在终端执行: compare_rnn_lstm_gru.bat
REM ============================================================

REM 让控制台按 UTF-8 显示，避免中文乱码
chcp 65001 >nul

set PYTHON=D:\anaconda3\envs\DSAC2.0\python.exe

if not exist "%PYTHON%" (
    echo [错误] 找不到 DSAC2.0 环境: %PYTHON%
    echo 请确认 conda 环境是否存在: conda env list
    pause
    exit /b 1
)

cd /d "%~dp0"
echo 使用环境: DSAC2.0
echo 工作目录: %CD%
echo ----------------------------------------
"%PYTHON%" compare_rnn_lstm_gru.py
echo ----------------------------------------
echo 运行结束
pause
