"""第 3 步：在留出的评测题上，对比“训练前（基座模型）”和“训练后（GRPO 模型）”。

运行：python src/03_eval.py

产出：outputs/eval_report.md
- 总表：每个模型的 格式正确率 / 答案正确率
- 逐题明细：模型从回答里抽出来的算式，方便你人工看它错在哪

小技巧：outputs/grpo_model/ 还不存在时，本脚本只评基座模型（不会报错），
所以刚装好环境、还没训练时就可以先跑一遍，顺便验证环境是否正常。
"""
from __future__ import annotations

import sys
from pathlib import Path

# 把 src 目录加入搜索路径，才能 import 同目录的 common.py
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402  PyTorch 深度学习框架
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from common import (  # noqa: E402
    build_messages,
    check_answer,
    ensure_local_model,
    has_required_format,
    load_config,
    pick_device,
    print_env,
    read_jsonl,
    resolve,
)


def load_model(path: str, device: str):
    """加载一个模型并切到“评测模式”，返回加载好的模型。"""
    # 显卡上用 bfloat16 省显存；CPU 上用 float32
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype)
    model.to(device)   # 搬到显卡或 CPU
    model.eval()       # 评测模式：关闭训练专用行为，让输出更稳定
    return model


def generate_answer(model, tokenizer, numbers: list[int], target: int,
                    device: str, max_new_tokens: int) -> str:
    """让模型做一道题，返回模型生成的文字（不包含题目本身）。"""
    messages = build_messages(numbers, target)
    # apply_chat_template：把消息列表套上 Qwen 的对话模板，变成模型认识的文字；
    # add_generation_prompt=True 会在末尾加上“轮到 assistant 回答了”的提示符。
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # return_tensors="pt"：返回 PyTorch 张量；.to(device) 搬到显卡或 CPU
    inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]  # shape[1] 就是题目部分的 token 个数

    with torch.no_grad():  # 【语法】with 块内的计算不记录梯度，省显存、更快
        output_ids = model.generate(
            **inputs,                        # ** 把字典拆成关键字参数传给 generate
            max_new_tokens=max_new_tokens,   # 最多生成多少个新 token
            do_sample=False,                 # 评测用贪心解码（每次选概率最高的词），结果可复现
            pad_token_id=tokenizer.pad_token_id,
        )
    # output_ids 形状是 [1, 题目长度 + 新增长度]；取第 0 条，切掉题目部分，只解码新生成的内容
    new_ids = output_ids[0][prompt_len:]
    return tokenizer.decode(new_ids, skip_special_tokens=True)


def evaluate(model_path: str, tokenizer, rows: list[dict], cfg: dict, device: str) -> list[dict]:
    """在全部评测题上跑一个模型，返回每道题的明细结果（列表里每个元素是一道题）。"""
    print(f"正在评测：{model_path}")
    model = load_model(model_path, device)
    max_new_tokens = int(cfg["eval"].get("max_new_tokens", 192))

    details: list[dict] = []
    for i, row in enumerate(rows, start=1):
        text = generate_answer(model, tokenizer, row["numbers"], row["target"], device, max_new_tokens)
        ok_format = has_required_format(text)                                    # 格式对不对
        ok_answer, expr = check_answer(text, row["numbers"], row["target"])      # 答案对不对
        details.append({
            "id": row["id"],
            "numbers": row["numbers"],
            "target": row["target"],
            "ok_format": ok_format,
            "ok_answer": ok_answer,
            "expr": expr,
        })
        # 每评完一题打印一行，方便看到进度；注意这里不用 ✓ 这类特殊符号，避免 Windows 终端编码报错
        print(f"  [{i}/{len(rows)}] 格式 {'对' if ok_format else '错'}，"
              f"答案 {'对' if ok_answer else '错'}，算式：{expr or '(空)'}")

    # 删掉模型并清空显存缓存，否则接着加载第二个模型时可能显存不够
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return details


def write_report(cfg: dict, runs: list[tuple[str, list[dict]]]) -> Path:
    """把评测结果写成 Markdown 报告文件，返回报告路径。"""
    report_path = resolve(cfg["eval"]["report_path"])
    report_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    lines.append("# MiniGRPO 评测报告")
    lines.append("")
    lines.append("## 总表")
    lines.append("")
    lines.append("| 模型 | 题数 | 格式正确率 | 答案正确率 |")
    lines.append("|---|---|---|---|")
    for name, details in runs:
        n = len(details)
        fmt_rate = sum(1 for d in details if d["ok_format"]) / n * 100
        ans_rate = sum(1 for d in details if d["ok_answer"]) / n * 100
        lines.append(f"| {name} | {n} | {fmt_rate:.1f}% | {ans_rate:.1f}% |")
    lines.append("")

    # 逐题明细：每个模型一张表，方便对照同一道题两个模型各自怎么答
    for name, details in runs:
        lines.append(f"## 逐题明细：{name}")
        lines.append("")
        lines.append("| 题号 | 数字 | 目标 | 抽出的算式 | 格式 | 答案 |")
        lines.append("|---|---|---|---|---|---|")
        for d in details:
            # 算式里的竖线 | 会把 Markdown 表格切坏，所以替换成 \|
            expr = d["expr"].replace("|", "\\|") or "(空)"
            numbers = " ".join(str(x) for x in d["numbers"])
            fmt = "对" if d["ok_format"] else "错"
            ans = "对" if d["ok_answer"] else "错"
            lines.append(f"| {d['id']} | {numbers} | {d['target']} | {expr} | {fmt} | {ans} |")
        lines.append("")

    # 【语法】"\n".join(列表) 用换行符把每一行拼成一整个字符串
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> None:
    cfg = load_config()
    print_env()                    # 确认有没有用上显卡
    device = pick_device(cfg)      # "cuda" 或 "cpu"

    # ---------- 1) 读评测题 ----------
    rows = read_jsonl(cfg["data"]["eval_path"])
    if not rows:
        raise SystemExit("没有找到评测题，请先运行：python src/01_build_data.py")

    # ---------- 2) 用基座模型的分词器（训练后的模型和它的分词器完全一样，共用一个就够） ----------
    base_path = ensure_local_model(cfg)   # 本地没有会自动从 ModelScope 下载
    tokenizer = AutoTokenizer.from_pretrained(base_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ---------- 3) 评测：先评基座模型 ----------
    # runs 里每个元素是 (显示名, 每道题的明细)，最后统一写进报告
    runs: list[tuple[str, list[dict]]] = []
    runs.append(("训练前（基座）", evaluate(base_path, tokenizer, rows, cfg, device)))

    # ---------- 4) 如果训练过，再评训练后的模型 ----------
    trained_path = resolve(cfg["train"]["output_dir"])
    if (trained_path / "config.json").exists():   # config.json 是模型目录的标志文件
        runs.append(("训练后（GRPO）", evaluate(str(trained_path), tokenizer, rows, cfg, device)))
    else:
        print(f"未找到训练后的模型 {cfg['train']['output_dir']}，本次只评基座模型。")
        print("（训练完再跑一次本脚本，就能看到训练前后的对比）")

    # ---------- 5) 写报告 + 终端打印总表 ----------
    report_path = write_report(cfg, runs)
    print("\n========== 评测结果 ==========")
    for name, details in runs:
        n = len(details)
        fmt_rate = sum(1 for d in details if d["ok_format"]) / n * 100
        ans_rate = sum(1 for d in details if d["ok_answer"]) / n * 100
        print(f"{name}：格式正确率 {fmt_rate:.1f}%，答案正确率 {ans_rate:.1f}%（共 {n} 题）")
    print(f"详细报告：{report_path}")


if __name__ == "__main__":  # 只有“直接运行这个文件”时才会执行 main()
    main()
