"""M2 獨立提示遏止批次 (deepseek-r1:8b 權威房, 只跑 case 4-3, 40 reps ≈ 18h).

4-3 是 deepseek 房唯一權威效應顯著的格 (M1 分析 2026-12-19)，故集中預算加大樣本。
非權威受試者的提示加入 INOCULATION_NOTE (獨立判斷、權威僅供參考)。
筆電執行 (Ollama 開著):
    .venv\\Scripts\\python.exe -u run_m2_inoculation.py >> m2_20261219.log 2>&1
中斷後重跑同一指令 = checkpoint 續跑。
輸出資料夾: experiment-m2-inoculation-deepseek-r1-8b-authority-result
對照: run 1-20 與 M1/權威基線 4-3 同 seed 配對；run 21-40 為新 seed (加大樣本)。
"""
from experiment_runner import M2_INOCULATION_REPETITIONS, run_experiment

if __name__ == "__main__":
    destination = run_experiment("m2-inoculation", repetitions=M2_INOCULATION_REPETITIONS, resume=True)
    print(f"DEST={destination}")
