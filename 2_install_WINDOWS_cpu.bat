@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
title Aero2d - установка для Windows x64
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0unpack_windows_cpu.ps1"
if errorlevel 1 (
    echo Не удалось распаковать комплект. Проверьте unpack-report.txt.
    pause
    exit /b 1
)
call "%~dp0Aero2d\2_install_WINDOWS_cpu.bat"
exit /b %ERRORLEVEL%
