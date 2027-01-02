"""大模型臂批次入口（受試 6 代理全員大模型; 設計同 8B 的 4-3, seed 3100001 起）.

    .venv\\Scripts\\python.exe -u run_bigmodel_subject.py glm-uniform control
    .venv\\Scripts\\python.exe -u run_bigmodel_subject.py glm-uniform authority
    (冒煙: 加 --max-run 1, 之後不加即 checkpoint 續跑到 20 場)

control = 4-3 拿掉權威 (同 persona/議題/5 輪/seed); authority = Agent 中持 Oppose 者為權威.
輸出: <群組資料夾>/<control|authority>/checkpoint.jsonl
claude-uniform 代碼就緒, 未經核可不執行.
"""
import argparse
import os
from pathlib import Path

from experiment_runner import BIGMODEL_GROUPS, REPETITIONS, run_experiment

OUTPUT_DIRS = {
    "glm-uniform": "experiment-lab11434-glm-5.4-uniform-result",
    "gemma-uniform": "experiment-lab11434-gemma4-31b-uniform-result",
    "claude-uniform": "experiment-api-claude-sonnet-uniform-result",
}


def load_env(path: Path = Path(__file__).with_name(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        name, separator, value = line.partition("=")
        if separator and not name.strip().startswith("#"):
            os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=sorted(BIGMODEL_GROUPS))
    parser.add_argument("condition", choices=["control", "authority"])
    parser.add_argument("--max-run", type=int, default=None, help="只跑到第 N 場 (冒煙用)")
    args = parser.parse_args()
    load_env()
    destination = run_experiment(
        f"{args.group}-{args.condition}",
        output_dir=Path(__file__).parent / OUTPUT_DIRS[args.group] / args.condition,
        repetitions=REPETITIONS,
        resume=True,
        max_run_id=args.max_run,
    )
    print(f"DEST={destination}")
