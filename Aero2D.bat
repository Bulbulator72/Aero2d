@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
title Aero2D
pushd "%~dp0"
if errorlevel 1 goto failed
set "PYTHONHOME="
set "PYTHONPATH="
set "VIRTUAL_ENV="
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PY=app\env\Scripts\python.exe"
if not exist "app\run.py" goto incomplete
if not exist "app\aero2d\gui.py" goto incomplete
if /I "%PROCESSOR_ARCHITECTURE%"=="AMD64" goto check
if /I "%PROCESSOR_ARCHITEW6432%"=="AMD64" goto check
echo Требуется Windows 10 или 11 x64 на компьютере Intel или AMD.
goto failed

:check
if not exist "app\env\.ready" goto setup
if not exist "%PY%" goto setup
"%PY%" -I -B -c "import sys,tkinter; sys.exit(sys.version_info[:2] != (3,12))" >nul 2>&1
if "%ERRORLEVEL%"=="0" goto launch

:setup
if not exist "app\install\requirements.lock" goto incomplete
echo Aero2D. Первый запуск или восстановление окружения на этом ПК.
echo Устанавливаю библиотеки из комплекта. Интернет не нужен.
set "BASE="
call :findpython
if defined BASE goto prepare
set "INSTALLER=app\install\python-3.12.10-amd64.exe"
if not exist "%INSTALLER%" goto incomplete
echo Требуется Python 3.12 x64 с Tcl/Tk. Запускаю установщик для текущего пользователя.
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; if ((Get-FileHash -LiteralPath $env:INSTALLER -Algorithm SHA256).Hash -ne '67b5635e80ea51072b87941312d00ec8927c4db9ba18938f7ad2d27b328b95fb') {exit 1}"
if not "%ERRORLEVEL%"=="0" goto incomplete
start "" /wait "%INSTALLER%" /passive /norestart InstallAllUsers=0 Include_launcher=0 Include_pip=1 Include_tcltk=1 Include_test=0 Include_doc=0 AssociateFiles=0 Shortcuts=0 PrependPath=0
set "RESULT=%ERRORLEVEL%"
if "%RESULT%"=="3010" goto reboot
call :findpython
if defined BASE goto prepare
echo Не удалось запустить Python 3.12 x64. Код установщика %RESULT%.
echo Откройте app\install\python-3.12.10-amd64.exe и проверьте установку Tcl/Tk и pip.
goto failed

:prepare
"%BASE%" %SELECTOR% -I -B -X utf8 app\run.py --install
if not "%ERRORLEVEL%"=="0" goto failed

:launch
set "MODE="
if /I "%~1"=="--check" set "MODE=--check"
"%PY%" -I -B -X utf8 app\run.py %MODE%
if not "%ERRORLEVEL%"=="0" goto failed
popd
exit /b 0

:findpython
set "SELECTOR="
set "PROBE=import sys,struct,venv,tkinter,ensurepip; assert sys.version_info[:2]==(3,12) and struct.calcsize('P')==8 and sys.prefix==sys.base_prefix; tkinter.Tcl()"
for %%P in ("%LocalAppData%\Programs\Python\Python312\python.exe" "%LocalAppData%\Aero2d\Python312\python.exe" "%ProgramW6432%\Python312\python.exe" "%ProgramFiles%\Python312\python.exe") do (
    if not defined BASE if exist "%%~P" (
        "%%~P" -I -B -c "%PROBE%" >nul 2>&1
        if not errorlevel 1 set "BASE=%%~P"
    )
)
if defined BASE exit /b 0
set "SELECTOR=-3.12"
for %%P in ("%SystemRoot%\py.exe" "%LocalAppData%\Programs\Python\Launcher\py.exe") do (
    if not defined BASE if exist "%%~P" (
        "%%~P" -3.12 -I -B -c "%PROBE%" >nul 2>&1
        if not errorlevel 1 set "BASE=%%~P"
    )
)
exit /b 0

:reboot
echo Установщик Python запросил перезагрузку. После неё снова запустите Aero2D.bat.
goto failed

:incomplete
echo Проверьте комплект. Распакуйте ZIP целиком в новую папку, например C:\Aero2D.
:failed
echo.
echo Запуск остановлен. Сохраните сообщение об ошибке выше.
if /I not "%~1"=="--check" pause
exit /b 1
