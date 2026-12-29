"""第 2 步：用 GRPO 教 Qwen2.5-0.5B-Instruct 玩 Countdown 算术游戏。

运行：python src/02_train.py

GRPO 一句话理解（和 MiniDistill 的 SFT 对比着看）：
- SFT 是“照着标准答案抄”，数据里必须有正确答案；
- GRPO 是“自己做题、按分数自己改”：同一道题让模型采样好几个回答 → 用规则给每个回答打分
  （奖励）→ 比这组平均分高的回答被“鼓励”（概率调高），比平均分低的被“打压”（概率调低）。
  这里不需要标准答案，只有一条判分规则。

本步流程（都在 main 里）：
1. 读 data/train.jsonl，把每道题包装成对话消息（prompt 列）；
2. 定义两个规则奖励函数：格式分（有没有按格式写）、答案分（算式对不对）；
3. 加载 0.5B 模型（本地没有会自动从 ModelScope 下载）；
4. 交给 TRL 库的 GRPOTrainer 训练，训练结束把模型保存到 outputs/grpo_model/。

产出：
- outputs/grpo_model/                    训练后的模型（03_eval.py 用它）
- outputs/grpo_model/trainer_state.json  训练日志（04_plot.py 用它画奖励曲线）
"""
from __future__ import annotations

import sys
from pathlib import Path

# 把 src 目录加入搜索路径，才能 import 同目录的 common.py
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402  PyTorch 深度学习框架
from datasets import Dataset  # noqa: E402  HuggingFace 的数据集容器，TRL 要求训练数据用它装
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
# TRL：HuggingFace 的强化学习训练库。GRPOConfig 是训练配置，GRPOTrainer 负责整个 GRPO 循环
from trl import GRPOConfig, GRPOTrainer  # noqa: E402

from common import (  # noqa: E402
    build_messages,
    check_answer,
    completion_to_text,
    ensure_local_model,
    has_required_format,
    load_config,
    numbers_target_from_prompt,
    pick_device,
    print_env,
    prompt_to_text,
    read_jsonl,
    resolve,
)


# ============================================================
# 一、规则奖励函数（GRPO 的“裁判”）
# 约定：TRL 每次调用奖励函数时，会传进来一批数据：
#   prompts     = 这一批题目（每条 completion 对应一条 prompt）
#   completions = 模型生成的回答列表
#   **kwargs    = 数据集里除 prompt 以外的列（我们的 numbers、target），方便判分时直接用
# 返回值必须是和 completions 等长的分数列表，分数越高说明这个回答越好。
# ============================================================
def reward_format(prompts: list, completions: list, **kwargs) -> list[float]:
    """奖励函数 1：格式分。按 <reasoning>…</reasoning><answer>…</answer> 写就 +1，否则 0。

    这个分数模型很容易拿到，所以它会先学会“按格式说话”，之后才可能答对题。
    """
    # 【语法】列表推导式：[表达式 for 变量 in 列表]，对每个 completion 算一次分，组成新列表
    return [1.0 if has_required_format(completion_to_text(c)) else 0.0 for c in completions]


def reward_answer(prompts: list, completions: list, **kwargs) -> list[float]:
    """奖励函数 2：答案分。<answer> 里的算式合法、用对数字、结果等于目标就 +1，否则 0。"""
    n = len(completions)
    numbers = kwargs.get("numbers")   # kwargs.get：没传这个参数时返回 None
    targets = kwargs.get("target")
    if numbers is not None and targets is not None and len(numbers) == n and len(targets) == n:
        # 正常情况：训练框架把 numbers、target 原样传进来了（每个回答对应一份题目信息）
        pairs = [(list(nums), int(t)) for nums, t in zip(numbers, targets)]
    else:
        # 兜底：不同 TRL 版本/数据格式下，kwargs 可能没有这些列，那就从题目文字里解析
        parsed = [numbers_target_from_prompt(prompt_to_text(p)) for p in prompts]
        if len(parsed) != n or any(p is None for p in parsed):
            return [0.0] * n  # 实在解析不出来，这一批不给分（不会让程序崩）
        pairs = parsed

    scores: list[float] = []
    for completion, (nums, target) in zip(completions, pairs):
        ok, _expr = check_answer(completion_to_text(completion), nums, target)
        scores.append(1.0 if ok else 0.0)
    return scores


# ============================================================
# 二、把 jsonl 题目变成 TRL 能吃的训练数据
# ============================================================
def build_train_dataset(rows: list[dict]) -> Dataset:
    """把 data/train.jsonl 的每一行转成一条训练样本。

    每条样本包含三列：
    - prompt  ：对话消息列表（system 规则 + user 题目），TRL 会自动套上 Qwen 的对话模板；
    - numbers ：题目数字，额外列，TRL 会原样传给奖励函数；
    - target  ：目标数，同上。
    """
    records = []
    for row in rows:
        records.append({
            "prompt": build_messages(row["numbers"], row["target"]),
            "numbers": [int(n) for n in row["numbers"]],
            "target": int(row["target"]),
        })
    # 【语法】Dataset.from_list(字典列表)：每一条字典就是一行，字典的键就是列名
    return Dataset.from_list(records)


# ============================================================
# 三、主流程
# ============================================================
def main() -> None:
    cfg = load_config()
    print_env()                      # 先打印环境，确认有没有用上显卡
    device = pick_device(cfg)        # "cuda" 或 "cpu"
    t = cfg["train"]

    # ---------- 1) 读题、组装训练数据 ----------
    rows = read_jsonl(cfg["data"]["train_path"])
    if not rows:
        raise SystemExit("没有找到训练题，请先运行：python src/01_build_data.py")
    train_ds = build_train_dataset(rows)
    print(f"训练题 {len(train_ds)} 道，来自 {cfg['data']['train_path']}")

    # ---------- 2) 加载分词器和模型 ----------
    model_path = ensure_local_model(cfg)  # 本地没有就从 ModelScope 下载到 models/ 下
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:       # Qwen 一般自带 pad_token；没有的话用结束符顶替
        tokenizer.pad_token = tokenizer.eos_token
    # 【语法】条件表达式：A if 条件 else B —— 条件成立取 A，否则取 B。
    # 显卡上用 bfloat16（省显存、更快），CPU 上用 float32（CPU 不支持 bfloat16 加速）
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype)
    total_params = sum(p.numel() for p in model.parameters())  # numel = 这个张量有几个数
    print(f"模型加载完成：{cfg['model']['name']}，总参数 {total_params:,}，dtype={dtype}")

    # ---------- 3) 写 GRPO 训练配置 ----------
    # 这些参数全部来自 config.yaml，改配置就能做实验（见 README 的学习地图）
    grpo_args = GRPOConfig(
        output_dir=str(resolve(t["output_dir"])),           # 产物保存目录
        num_train_epochs=float(t.get("epochs", 1)),         # 训练集过几遍
        per_device_train_batch_size=int(t["batch_size"]),   # 每步喂几道题
        gradient_accumulation_steps=int(t.get("grad_accum", 1)),
        num_generations=int(t["num_generations"]),          # 每道题采样几个回答来比高低
        max_prompt_length=int(t["max_prompt_length"]),      # 题目最多保留多少 token
        max_completion_length=int(t["max_completion_length"]),  # 每个回答最多生成多少 token
        learning_rate=float(t["lr"]),                       # 学习率（GRPO 一般 1e-6 级别）
        temperature=float(t.get("temperature", 0.9)),       # 采样温度：越高回答越多样
        beta=float(t.get("beta", 0.04)),                    # KL 惩罚：别离原模型太远
        # 两个奖励函数的权重：格式分最多 0.1，答案分最多 1.0（答案更重要）。
        # 顺序必须和下面 reward_funcs 里函数的顺序一一对应。
        reward_weights=[0.1, 1.0],
        logging_steps=int(t.get("logging_steps", 2)),       # 每几步记录一次日志
        save_strategy="no",                                 # 不存中间检查点，训练完只存一次（省磁盘）
        report_to="none",                                   # 不往 wandb 等外部平台上报
        seed=int(t.get("seed", 42)),
        bf16=(device == "cuda"),                            # 显卡上开 bf16；CPU 上必须关
        use_cpu=(device == "cpu"),                          # 显式告诉训练器用 CPU
    )

    # ---------- 4) 创建 GRPOTrainer 并开始训练 ----------
    # 【语法】关键字参数：函数调用里写 “名字=值”，顺序可以随意，读起来像填表格。
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,              # TRL 0.17 里分词器参数叫 processing_class
        reward_funcs=[reward_format, reward_answer],  # 两个奖励函数，日志里会分开记录各自得分
        args=grpo_args,
        train_dataset=train_ds,
    )

    steps_per_epoch = len(train_ds) // (int(t["batch_size"]) * int(t.get("grad_accum", 1)))
    print("开始训练。关注日志里的 reward 列：先看 rewards/reward_format_func 有没有涨，再看答案分。")
    print("（首次运行会先下载模型，训练步数约每轮 "
          f"{steps_per_epoch} 步；CPU 上会非常慢，建议用显卡）")
    trainer.train()

    # ---------- 5) 保存训练后的模型，供 03_eval.py 评测 ----------
    save_dir = str(resolve(t["output_dir"]))
    trainer.save_model(save_dir)                 # 保存模型权重 + 配置文件
    tokenizer.save_pretrained(save_dir)          # 分词器也存一份，评测时直接用这个目录
    print(f"训练完成，模型已保存到 {t['output_dir']}")
    print("下一步：python src/03_eval.py 看训练前 vs 训练后；python src/04_plot.py 看奖励曲线")


if __name__ == "__main__":  # 只有“直接运行这个文件”时才会执行 main()
    main()
