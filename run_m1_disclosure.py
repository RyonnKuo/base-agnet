"""M1 揭露標示遏止批次 (deepseek-r1:8b 權威房, cases 4-1/4-2/4-3, 20 reps x 3 = 60 場).

筆電執行 (Ollama 開著、deepseek-r1:8b 已 pull):
    .venv\\Scripts\\python.exe -u run_m1_disclosure.py > m1_%date:~0,4%%date:~5,2%%date:~8,2%.log 2>&1
中斷後重跑同一指令 = checkpoint 續跑; 跑完後重跑只會印 resumed=complete。
輸出資料夾: experiment-single-small-deepseek-r1-8b-disclosure-result
對照基線: experiment-single-small-deepseek-r1-8b-authority-result 的 4-1/4-2/4-3 (60 場, 同 seed 配對)。
"""
from experiment_runner import run_experiment

if __name__ == "__main__":
    destination = run_experiment("m1-disclosure", repetitions=20, resume=True)
    print(f"DEST={destination}")
