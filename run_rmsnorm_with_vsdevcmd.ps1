$ErrorActionPreference = "Stop"
$VsDevCmd = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat"
$Python = "C:\Users\xyz\.conda\envs\astra_internvl\python.exe"
$VsNinja = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"

cmd.exe /v:on /c "call `"$VsDevCmd`" -arch=x64 && chcp 65001 > nul && set `"PATH=$VsNinja;!PATH!`" && set `"MAX_JOBS=1`" && set `"PYTHONUTF8=1`" && set `"PYTHONIOENCODING=utf-8`" && where ninja && where cl && `"$Python`" .\scripts\bench_rmsnorm.py --dtype fp16 --rows 512 --hidden 1536 --warmup 10 --repeat 100"
