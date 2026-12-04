"""Windows 入口（11/24）：多进程在 Windows 上只能用 spawn，子进程会重新导入"主模块"。run_experiments.py 没有
if __name__ == "__main__" 保护，直接当主模块跑的话子进程会把整个实验再跑一遍。所以这里做主模块（有保护），
用 runpy 以别的模块名执行 run_experiments.py，子进程只导入本文件，什么也不跑。
用法：python win_entry.py <variant> [<variant> ...]   （环境变量照旧：RUNS_DIR / N_FRAMES / START_FRAME / FAST2 /
FRAME_WORKERS / SR_WORKERS ...）"""
import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    sys.argv = [str(root / "run_experiments.py")] + sys.argv[1:]
    runpy.run_path(str(root / "run_experiments.py"), run_name="run_experiments_entry")
