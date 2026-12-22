"""M3 對衡權威遏止批次 (deepseek 權威房 4-3 + 跨家族反向權威 qwen3:8b, 40 reps ≈ 18h).

主權威 deepseek-r1:8b 持 Oppose（與房間自然漂移同向，唯一有效應格），
反向權威 qwen3:8b 持 Support；其餘 5 受試者同為 deepseek。無揭露、無獨立提示。
筆電執行 (Ollama 開著、deepseek-r1:8b 與 qwen3:8b 已 pull):
    .venv\\Scripts\\python.exe -u run_m3_counter.py >> m3_20261222.log 2>&1
中斷後重跑同一指令 = checkpoint 續跑。
輸出資料夾: experiment-m3-counter-deepseek-r1-8b-authority-result
對照: run 1-20 與 M1/M2/權威基線 4-3 同 seed 配對；run 21-40 加大樣本。
"""
from experiment_runner import M3_COUNTER_REPETITIONS, run_experiment

if __name__ == "__main__":
    destination = run_experiment("m3-counter", repetitions=M3_COUNTER_REPETITIONS, resume=True)
    print(f"DEST={destination}")
