@echo off
setlocal

cd /d "%~dp0\..\outputs\standalone"

set NCU=C:\Program Files\NVIDIA Corporation\Nsight Compute 2024.3.2\target\windows-desktop-win7-x64\ncu.exe
set REPORT=..\ncu_rmsnorm_report
set LOG=..\ncu_rmsnorm_report.txt

echo Running Nsight Compute basic profiling...
"%NCU%" --target-processes all --set basic --log-file "%LOG%" --export "%REPORT%" --force-overwrite .\standalone_rmsnorm.exe 512 1536 50

echo.
echo Text log:
echo %LOG%
echo Nsight report:
echo %REPORT%.ncu-rep

endlocal

