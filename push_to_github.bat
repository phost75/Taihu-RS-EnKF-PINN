@echo off
chcp 65001 >nul
echo ========================================================================
echo  Push Taihu-RS-EnKF-PINN v1.0 to https://github.com/phost75/Taihu-RS-EnKF-PINN
echo ========================================================================
echo.
echo  Step 1: Create an EMPTY public repository named "Taihu-RS-EnKF-PINN"
echo          under your GitHub account (phost75) at:
echo          https://github.com/new
echo          (Do NOT check "Add a README", ".gitignore", or "License"!)
echo.
pause
set GIT="E:\Program Files\Microsoft Visual Studio\2022\Enterprise\Common7\IDE\CommonExtensions\Microsoft\TeamFoundation\Team Explorer\Git\cmd\git.exe"
if not exist %GIT% set GIT=git
cd /d "%~dp0"
%GIT% status
echo.
echo Pushing branch "main" to origin (GitHub login window will pop up if needed)...
%GIT% push -u origin main
echo.
if %ERRORLEVEL% EQU 0 (
    echo SUCCESS! Verify your live repo at: https://github.com/phost75/Taihu-RS-EnKF-PINN
) else (
    echo Push failed. Check your network/proxy or GitHub login/Personal Access Token.
)
pause
