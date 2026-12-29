# MiniGRPO 最小 GRPO 工坊

面向初学者的最小可运行流程：**内置生成 Countdown 算术题 → 用 GRPO（规则奖励）训练小模型 Qwen2.5-0.5B-Instruct → 对比训练前后**。只为跑通流程、看懂 GRPO 每一步在做什么，不追求模型效果。全程不需要任何 API Key。

```
01_build_data ──▶ data/train.jsonl（训练题）
                  data/eval.jsonl（评测题，不参与训练）
                        │
                        ▼
02_train（GRPO：采样→规则打分→更新）──▶ outputs/grpo_model/ + trainer_state.json
                        │                                   │
                        ▼                                   ▼
03_eval ──▶ outputs/eval_report.md             04_plot ──▶ outputs/reward_curve.png
            （训练前 vs 训练后）
```

## 程序流程图（先看大概，再看细节）

### 先看大概：四步走

```mermaid
flowchart LR
    A["1. 出题：随机造算术题"] --> B["2. 练题：模型自己答，规则打分，自己改"]
    B --> C["3. 考试：训练前后各考一遍"]
    C --> D["4. 看曲线：奖励有没有涨"]
```

### 再看细节：每一步在做什么

```mermaid
flowchart TD
    subgraph B["01_build_data.py 造题"]
        B1["随机造 Countdown 题：从答案反推算式，保证有解"] --> B2["去重，凑够 n_train + n_eval 道"]
        B2 --> B3["写 data/train.jsonl 与 data/eval.jsonl（两边不重叠）"]
    end
    subgraph T["02_train.py GRPO 训练"]
        T1["读 train.jsonl，组装 prompt + numbers + target"] --> T2["加载 Qwen2.5-0.5B-Instruct"]
        T2 --> T3["GRPOTrainer 每步：同一道题采样 num_generations 个回答"]
        T3 --> T4["规则奖励：格式分（格式写全得 1，权重 0.1）+ 答案分（算式合法且用对数字且等于目标得 1，权重 1.0）"]
        T4 --> T5["组内比较高低 + KL 惩罚，更新模型"]
        T5 --> T3
        T5 --> T6["保存 outputs/grpo_model/ + trainer_state.json"]
    end
    subgraph E["03_eval.py 评测"]
        E1["加载基座模型逐题贪心生成 → 格式/答案规则判分"] --> E2["若已有 grpo_model，再评训练后模型"]
        E2 --> E3["写 outputs/eval_report.md 总表 + 逐题明细"]
    end
    subgraph P["04_plot.py 画图"]
        P1["读 trainer_state.json 的 log_history"] --> P2["画总分 / 格式分 / 答案分三条曲线 → outputs/reward_curve.png"]
    end
    B3 --> T1
    T6 --> E1
    T6 --> P1
```

## 阅读路线（初学者从这里开始）

不用按字母顺序啃代码，按下面顺序看最省力：

1. **先看数据长什么样**：跑完 `01_build_data.py` 后用 VS Code 打开 `data/train.jsonl`，每行就是一道题：`numbers` 是可用数字，`target` 是目标数，`solution` 是造题时顺手记下的参考算式（训练和评测都不看它）。
2. **`src/common.py`（工具箱）**：只挑 5 处看 —— `load_config`（读配置）、`read_jsonl` / `write_jsonl`（读写数据）、`build_messages`（题目文字长什么样）、`check_answer`（算式判分，GRPO 的“裁判”核心）、`print_env` / `pick_device`（环境与显卡）。
3. **`src/01_build_data.py`**：看 `make_puzzle()`（从答案反推题目，所以一定有解）和 `main()` 里的 1) 2) 3) 四段。
4. **`src/02_train.py`**：先看 `reward_format` 与 `reward_answer`（两个规则奖励函数，各 10 行），再看 `main()` 里的 1) ~ 5) 五段，中间那一大段 `GRPOConfig(...)` 就是填参数表。
5. **`src/03_eval.py`**：看 `generate_answer()`（让模型做一道题）和 `evaluate()` / `main()`，打开 `outputs/eval_report.md` 对照结果。
6. **`src/04_plot.py`**：看 `main()` 怎么从 `trainer_state.json` 里取数并画图，对照 `outputs/reward_curve.png`。

**看代码的小技巧**

- 在编辑器里搜索 `【语法】`，可以集中查看所有 Python 语法点的解释（列表推导式、with、f-string、类、tensor 等）。
- 先读函数名和 docstring（函数体开头三引号里的说明），再看 `main()` 里的中文注释，最后才抠细节。
- 看不懂的语法先记住“它一句话能干什么”，当成黑盒用即可，跑通流程后再回头细看。

## 环境要求

- Python 3.12
- 一块 NVIDIA 显卡（4070 Ti Super 16G 绰绰有余；纯 CPU 也能验证流程，但训练会非常慢）
- 不需要 API Key；需要能访问 ModelScope（首次下载模型）
- 依赖版本已固定在 `requirements.txt`（这组版本互相兼容，且都支持 Python 3.12）

## 安装

在项目根目录打开 PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# 先装与本机 CUDA 匹配的 torch（示例为 CUDA 12.4，其他版本见 pytorch.org）
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## 配置

```powershell
Copy-Item config.example.yaml config.yaml
```

`config.yaml` 里不需要填任何 Key；`device: "auto"` 会自动选择：有 CUDA 显卡就用显卡，没有就退回 CPU。`config.yaml` 已被 `.gitignore` 忽略，不会提交到 git。

## 运行（按顺序）

```powershell
python src/01_build_data.py   # 生成 300 道训练题 + 60 道评测题
python src/03_eval.py         # 先只评基座模型，顺便验证环境（提示“未找到训练后模型”属正常）
python src/02_train.py        # GRPO 训练 Qwen2.5-0.5B-Instruct
python src/03_eval.py         # 再评一次：训练前 vs 训练后
python src/04_plot.py         # 画奖励曲线
```

### 每步做什么、产出什么

| 步骤 | 做什么 | 产出 | 观察点 |
|---|---|---|---|
| 01_build_data | 随机造 Countdown 题（从答案反推，保证有解），去重后切出训练集和评测集 | `data/train.jsonl`、`data/eval.jsonl` | 3 个数字、目标 ≤ 100，先自己心算两道 |
| 02_train | 读训练题；每题采样 `num_generations` 个回答；规则打分；GRPOTrainer 更新模型；只保存最终模型 | `outputs/grpo_model/`、`trainer_state.json` | 日志里 `rewards/reward_format_func` 先涨，`reward_answer_func` 后涨 |
| 03_eval | 在留出题上分别跑基座和训练后的模型，规则判分 | `outputs/eval_report.md` | 格式正确率、答案正确率的变化；逐题算式 |
| 04_plot | 读训练日志画图 | `outputs/reward_curve.png` | 三条曲线分别对应：总分、格式分、答案分 |

### 奖励怎么算（和 MiniDistill 的 SFT 对比着看）

- **SFT（MiniDistill）**：数据里必须有标准答案，模型“照着抄”。
- **GRPO（本项目）**：数据里没有标准答案，模型“自己做题、按分数自己改”：
  1. 同一道题采样 `num_generations` 个回答；
  2. 每个回答按规则打分：格式分（`<reasoning>…</reasoning><answer>…</answer>` 写全得 1，权重 0.1）、答案分（算式合法、每个数字恰好用一次、结果等于目标得 1，权重 1.0）；
  3. 组内比较：比这组平均分高的回答被“鼓励”，比平均分低的被“打压”；
  4. `beta` 控制 KL 惩罚，防止模型为了奖励“跑偏”。

## 学习地图（建议动手改一改）

1. **`num_generations`**：4 → 2 或 8，看奖励曲线和每步耗时的变化（越大越吃显存）。
2. **`temperature`**：0.9 → 0.5 或 1.2，看回答多样性（同一道题采出来的几个回答是否一样）和答案分。
3. **题目难度**：`n_numbers` 3 → 4 或 `number_max` 10 → 15 会明显变难；想先看到效果可以把 `n_numbers` 改成 2 做热身。
4. **训练轮数**：`epochs` 1 → 3，看奖励是不是还在涨；`lr`、`beta` 改大改小对比曲线。
5. **奖励权重**：改 `02_train.py` 里的 `reward_weights=[0.1, 1.0]`，看格式分和答案分谁涨得更快。
6. **换更大的模型**：把 `config.yaml` 的 `model.name` 和 `model.local_dir` 换成 `Qwen/Qwen2.5-1.5B-Instruct`（16G 显存可以直接全参训），其余不用动。

## 常见问题

- **提示 CUDA 不可用 / 训练慢得像卡住**：多半是装成了 CPU 版 torch。运行 `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` 检查，`True` 才用上显卡；按 README 重装对应 CUDA 版本的 torch。
- **显存不足**：调小 `train.batch_size`、`train.num_generations`、`train.max_completion_length`。
- **模型下载慢 / 失败**：确认能访问 ModelScope；模型下在 `models/` 下，下载一次即可复用。
- **奖励一直是 0 或几乎不动**：先看格式分有没有涨；0.5B 前期答案分全 0 很正常。格式分也不涨时，检查 `max_completion_length` 是否太小（回答被截断），可把 `epochs` 加到 2~3 再观察。
- **报 GRPOConfig / GRPOTrainer 参数不认识**：依赖被升级了，按 `requirements.txt` 的固定版本重新安装。
- **想重来一遍**：删除 `outputs/` 即可（`data/` 可重新生成，`models/` 保留免得重下）。
- **key 会泄露吗**：本项目不需要任何 Key。
