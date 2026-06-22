$ErrorActionPreference = "Stop"
$Python = "C:\Users\xyz\.conda\envs\astra_internvl\python.exe"

& $Python .\scripts\env_check.py
& $Python .\scripts\benchmark_inference.py --dtype fp16 --max-new-tokens 16 --warmup 1 --repeat 2
& $Python .\scripts\weight_only_quant_demo.py --repeat 30
& $Python .\scripts\bench_rmsnorm.py --dtype fp16 --repeat 50

