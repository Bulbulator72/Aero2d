@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
if not exist "%~dp0Aero2d\7_aero2d_WINDOW.bat" (
    echo Сначала запустите 2_install_WINDOWS_cpu.bat.
    pause
    exit /b 1
)
call "%~dp0Aero2d\7_aero2d_WINDOW.bat"
exit /b %ERRORLEVEL%
