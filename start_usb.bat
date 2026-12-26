@echo off
setlocal enabledelayedexpansion
set "PORT=%~1"
if "%PORT%"=="" set "PORT=8765"

set "ADB_BIN="
if defined ADB if exist "%ADB%" set "ADB_BIN=%ADB%"
if not defined ADB_BIN (
  where adb >nul 2>nul && for /f "delims=" %%I in ('where adb') do set "ADB_BIN=%%I"
)
if not defined ADB_BIN if defined ANDROID_HOME if exist "%ANDROID_HOME%\platform-tools\adb.exe" set "ADB_BIN=%ANDROID_HOME%\platform-tools\adb.exe"
if not defined ADB_BIN if defined LOCALAPPDATA if exist "%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe" set "ADB_BIN=%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe"

if defined ADB_BIN (
  "%ADB_BIN%" get-state >nul 2>nul && (
    "%ADB_BIN%" reverse tcp:%PORT% tcp:%PORT%
    echo [OK] USB adb reverse ready: phone 127.0.0.1:%PORT% -^> PC :%PORT%
  ) || (
    echo [i] No USB device attached yet; Wi-Fi discovery still works.
  )
) else (
  echo [i] adb not found; starting server for Wi-Fi mode.
)

python "%~dp0rayleighstack_server.py" --port %PORT%
