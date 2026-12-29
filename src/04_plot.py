"""第 4 步（可选）：把 GRPO 训练过程中的奖励画成折线图。

运行：python src/04_plot.py
读的是 outputs/grpo_model/trainer_state.json（02_train.py 训练完自动生成），
产出 outputs/reward_curve.png。

图里的线：
- reward：加权总分（格式分 × 0.1 + 答案分 × 1.0）
- rewards/reward_format_func/mean：格式奖励平均分（多少比例的回答格式合格）
- rewards/reward_answer_func/mean：答案奖励平均分（多少比例的回答算对）
正常情况下，格式分会先涨，答案分后涨——这就是 0.5B 模型学会做题的顺序。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# 把 src 目录加入搜索路径，才能 import 同目录的 common.py
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402  画图库
matplotlib.use("Agg")  # 不弹窗口，直接把图保存成文件（没有图形界面也能用）
import matplotlib.pyplot as plt  # noqa: E402

from common import load_config, resolve  # noqa: E402

# 日志里各指标的名字 → 图例里的中文说明
LABELS = {
    "reward": "总分 reward（格式分×0.1 + 答案分×1.0）",
    "rewards/reward_format_func/mean": "格式奖励：按格式作答的比例",
    "rewards/reward_answer_func/mean": "答案奖励：算对的比例",
}


def main() -> None:
    cfg = load_config()
    state_path = resolve(cfg["train"]["output_dir"]) / "trainer_state.json"
    if not state_path.exists():
        raise SystemExit(f"没有找到训练日志 {state_path}\n请先运行：python src/02_train.py")

    # json.loads 把文件里的 JSON 字符串变成 Python 的字典
    state = json.loads(state_path.read_text(encoding="utf-8"))
    log_history = state.get("log_history", [])
    # 只保留真正记录了奖励的训练日志行（汇总行之类可能没有 reward 字段）
    rows = [entry for entry in log_history if "reward" in entry]
    if not rows:
        raise SystemExit("训练日志里没有 reward 记录，无法画图。")

    steps = [entry.get("step", i + 1) for i, entry in enumerate(rows)]  # 横轴：训练步数

    # Windows 上 matplotlib 默认字体不含中文，会显示成方框；这里优先用微软雅黑/黑体
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False  # 让负号正常显示

    fig, ax = plt.subplots(figsize=(9, 5))  # fig 是整张画布，ax 是里面的坐标轴
    for key in LABELS:
        values = [entry.get(key) for entry in rows]  # 取每一行的这个指标，可能是 None
        if not any(v is not None for v in values):
            continue  # 日志里没有这个指标就跳过
        xs = [s for s, v in zip(steps, values) if v is not None]
        ys = [v for v in values if v is not None]
        ax.plot(xs, ys, marker="o", label=LABELS[key])

    ax.set_xlabel("训练步数 step")
    ax.set_ylabel("奖励值（越高越好）")
    ax.set_title("MiniGRPO 训练过程奖励曲线")
    ax.grid(alpha=0.3)   # alpha 控制透明度，网格淡一点不抢眼
    ax.legend()          # 显示图例（每条线代表什么）
    fig.tight_layout()   # 自动调整边距，防止文字被裁掉

    plot_path = resolve(cfg["eval"].get("plot_path", "outputs/reward_curve.png"))
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=130)  # dpi 越大图越清晰、文件越大
    plt.close(fig)                    # 关闭画布，释放内存

    print(f"奖励曲线已保存：{plot_path}")
    print(f"共 {len(rows)} 个记录点；第一条 reward = {rows[0].get('reward')}，"
          f"最后一条 reward = {rows[-1].get('reward')}")


if __name__ == "__main__":  # 只有“直接运行这个文件”时才会执行 main()
    main()
