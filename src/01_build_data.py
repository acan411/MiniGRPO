"""第 1 步：生成 Countdown 算术题（训练集 + 留出评测集）。

运行：python src/01_build_data.py

什么是 Countdown：给你几个数字和一个目标数，用 + - * / 和括号，把每个数字恰好用一次，算出目标数。
例：数字 3, 7, 6，目标 11 → 6*3-7 = 11。

为什么要自己生成题：
- 不联网、不下载任何数据集，天然适合离线跑通流程；
- 每题都是从“答案”反着造出来的，所以保证一定有解，不会出现无解的废题。

产出：
- data/train.jsonl  训练题（给 02_train.py 用）
- data/eval.jsonl   留出评测题（给 03_eval.py 用，绝不参与训练）
每行格式：{"id": 1, "numbers": [3, 7, 6], "target": 11, "solution": "((6*3)-7)"}
其中 solution 是造题时顺手记下的参考答案，只用于人工检查；训练和评测都不看它
（GRPO 的判分只看“算式算出来对不对”，不比对参考答案）。
"""
from __future__ import annotations

import random  # 造题用的随机数（01 不调用通义 API，整个生成过程纯本地）
import sys
from pathlib import Path

# 把 src 目录加入搜索路径，才能 import 同目录的 common.py
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import load_config, write_jsonl  # noqa: E402

# 允许使用的四则运算符
OPS = ["+", "-", "*", "/"]
# 目标数上限：太大的目标对 0.5B 小模型太困难，1~100 的题已经足够有挑战
MAX_TARGET = 100


def make_puzzle(n_numbers: int, number_max: int, rng: random.Random) -> tuple[list[int], int, str] | None:
    """随机造一道“一定有解”的题，返回 (数字列表, 目标, 参考算式)；这次没造合适就返回 None。

    造法（从答案反推题目）：
    1. 随机抽 n_numbers 个 1~number_max 的数字并打乱顺序；
    2. 从左到右，每次给“当前结果”和下一个数字之间随机配一个运算符；
    3. 算出来的结果就是目标数——题目自然一定有解。
    为了保证结果始终是正整数，减法减出 0 或负数、除法除不尽、目标超过 MAX_TARGET 时都放弃这次。
    """
    numbers = [rng.randint(1, number_max) for _ in range(n_numbers)]
    order = numbers[:]      # 复制一份再打乱，保留原始 numbers 的顺序
    rng.shuffle(order)      # 原地打乱

    value = order[0]        # 当前算到的结果
    expr = str(order[0])    # 当前算式文本，如 "(6*3)"
    for n in order[1:]:     # 【语法】列表切片 [1:] 表示“从第 2 个元素到末尾”
        op = rng.choice(OPS)  # 从 OPS 里随机选一个运算符
        if op == "+":
            value = value + n
        elif op == "-":
            value = value - n
        elif op == "*":
            value = value * n
        else:  # 除法
            if n == 0 or value % n != 0:  # 除不尽（或除以 0）就放弃这次造题
                return None
            value = value // n            # // 是整数除法，这里保证能整除
        if value <= 0:                    # 减出 0 或负数就放弃，保证目标数是正整数
            return None
        expr = f"({expr}{op}{n})"         # 用括号把这一步包起来，保证算式按我们算的顺序运算

    if not (1 <= value <= MAX_TARGET):    # 目标太大就放弃
        return None
    return numbers, value, expr


def main() -> None:
    """主流程：读配置 → 循环造题去重 → 切成训练集和评测集 → 写文件 → 打印示例。"""
    cfg = load_config()
    data = cfg["data"]

    # 1) 读出配置项
    n_train = int(data["n_train"])            # 训练题数量
    n_eval = int(data["n_eval"])              # 评测题数量
    n_numbers = int(data.get("n_numbers", 3)) # 每题给几个数字
    number_max = int(data.get("number_max", 10))
    seed = int(data.get("seed", 42))          # 随机种子：固定后每次生成的题完全一样，便于复现
    rng = random.Random(seed)                 # 【语法】random.Random(seed) 创建一个独立的随机数生成器

    # 2) 循环造题，直到凑够 n_train + n_eval 道不重复的题
    total = n_train + n_eval
    puzzles: list[dict] = []
    seen: set[tuple[tuple[int, ...], int]] = set()  # 已出现过的题（排序后的数字 + 目标），用来去重
    attempts = 0
    max_attempts = total * 200                      # 防止极端配置下无限循环
    while len(puzzles) < total and attempts < max_attempts:
        attempts += 1
        made = make_puzzle(n_numbers, number_max, rng)
        if made is None:                # 这次没造好，跳过
            continue
        numbers, target, solution = made
        # 【语法】tuple(sorted(numbers)) 把数字排序后转成元组，元组才能放进 set（列表不能放进 set）
        key = (tuple(sorted(numbers)), target)
        if key in seen:                 # 和已有的题重复了，跳过
            continue
        seen.add(key)
        puzzles.append({"numbers": numbers, "target": target, "solution": solution})

    if len(puzzles) < total:
        raise SystemExit(
            f"只造出 {len(puzzles)} 道不重复的题，没达到 {total} 道。\n"
            "请把 config.yaml 里的 n_numbers 调大一点，或把 n_train + n_eval 调小一点。"
        )

    # 3) 切成两份：前 n_train 道训练，后 n_eval 道评测（两边完全不重叠）
    # 【语法】enumerate(列表, start=1) 同时给出“序号”和“元素”，序号从 1 开始
    train_rows = [
        {"id": i, "numbers": p["numbers"], "target": p["target"], "solution": p["solution"]}
        for i, p in enumerate(puzzles[:n_train], start=1)
    ]
    eval_rows = [
        {"id": i, "numbers": p["numbers"], "target": p["target"], "solution": p["solution"]}
        for i, p in enumerate(puzzles[n_train:], start=1)
    ]

    # 4) 写文件（write_jsonl 会自动创建 data/ 目录）
    write_jsonl(data["train_path"], train_rows)
    write_jsonl(data["eval_path"], eval_rows)

    # 5) 打印结果和几道示例，方便你打开看一眼题目长什么样
    print(f"造题尝试 {attempts} 次，得到不重复题目 {len(puzzles)} 道")
    print(f"训练题 {len(train_rows)} 道 -> {data['train_path']}")
    print(f"评测题 {len(eval_rows)} 道 -> {data['eval_path']}")
    print("示例（前 3 道训练题）：")
    for row in train_rows[:3]:
        print(f"  数字 {row['numbers']} 目标 {row['target']}  参考算式 {row['solution']}")
    print("下一步：打开 data/train.jsonl 看几行，然后运行 python src/03_eval.py 或 python src/02_train.py")


if __name__ == "__main__":  # 只有“直接运行这个文件”时才会执行 main()
    main()
