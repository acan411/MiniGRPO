"""公共工具模块（整个项目的“工具箱”）。

01~04 四个脚本都会 import（导入）这里面的函数，建议最先看这个文件。
它只做五类事：
1. 读配置：load_config
2. 读写 jsonl 数据：read_jsonl / write_jsonl
3. 组装题目：build_messages / prompt_to_text / completion_to_text
4. 规则判分（GRPO 的“裁判”）：has_required_format / check_answer / extract_answer_expr
5. 环境与模型准备：print_env / pick_device / ensure_local_model

初学者提示：函数名后面的 `a: str` 表示“建议传字符串”，`-> bool` 表示“返回布尔值”，
这些叫类型注解，只是给人看的提示，写错也不影响运行，看不懂可以先忽略。
注释里带【语法】字样的是 Python 语法解释，可用编辑器搜索“【语法】”集中查看。
"""
from __future__ import annotations  # 让类型注解延迟求值，写 int | None 这类写法更省心

import ast      # 把算式字符串解析成语法树，用来安全地计算 "6*3-7" 这种表达式
import json     # 处理 jsonl（每行一个 JSON 对象）文件
import re       # 正则表达式，用来抠 <answer>...</answer>
from fractions import Fraction  # 精确分数：1/3 就是 1/3，不会变成有误差的小数
from pathlib import Path        # 面向对象的文件路径工具，比字符串拼接更不容易出错
from typing import Any          # 表示“任意类型”，主要用于类型注解

import yaml  # 读 config.yaml

# __file__ 是当前文件路径；.resolve() 转绝对路径；.parent 是上一级目录。
# 本文件在 <项目>/src/common.py，所以连续两次 .parent 就得到项目根目录。
ROOT = Path(__file__).resolve().parent.parent


# ============================================================
# 一、配置相关
# ============================================================
def resolve(path: str | Path) -> Path:
    """把配置里的相对路径（如 "data/train.jsonl"）转成绝对路径。

    规则：绝对路径原样返回；相对路径一律当作“相对项目根目录”。
    这样无论你在哪个目录下执行 python src/01_build_data.py，都不会找不到文件。
    """
    p = Path(path)
    return p if p.is_absolute() else ROOT / p  # Path 对象可以用 / 拼接路径


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """读取 config.yaml 并返回一个字典（dict）。本项目不需要任何 API Key。"""
    cfg_path = resolve(path) if path else ROOT / "config.yaml"
    if not cfg_path.exists():  # 配置文件不存在时，直接给出友好提示并结束程序
        raise SystemExit(
            f"未找到配置文件 {cfg_path}\n"
            "请先把 config.example.yaml 复制为 config.yaml（不改任何内容也能直接跑）。"
        )
    # with 语句：打开文件，代码块结束后自动关闭，不用手动 close
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)  # yaml 会被解析成嵌套字典，cfg["data"]["n_train"] 这样取值
    return cfg


# ============================================================
# 二、读写 jsonl 数据文件
# jsonl = 每行一个 JSON 对象，用记事本/VS Code 打开就能直接读懂。
# ============================================================
def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """把整个 jsonl 文件读成一个 list（列表），列表里每个元素是一行对应的 dict。

    文件不存在时返回空列表 []，这样调用方不会因为“文件还没生成”而报错。
    """
    p = resolve(path)
    records: list[dict[str, Any]] = []
    if not p.exists():
        return records
    with p.open("r", encoding="utf-8") as f:
        for line in f:            # 逐行读，文件很大也不会一次性占满内存
            line = line.strip()   # 去掉行首尾空白和换行符
            if line:              # 跳过空行
                records.append(json.loads(line))  # 把这一行 JSON 字符串变成 dict
    return records


def write_jsonl(path: str | Path, records: list[dict[str, Any]]) -> None:
    """把一批记录整体覆盖写入 jsonl 文件（"w" = write 覆盖模式）。

    ensure_ascii=False 让中文原样写入而不是变成 \\uXXXX。
    """
    p = resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)  # 父目录不存在就创建（parents=True 表示可以连建多级）
    with p.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ============================================================
# 三、组装题目 & 统一各种文本形态
# ============================================================
# 给模型的系统提示词：说清规则和输出格式。
# 【语法】相邻的两个字符串字面量会自动拼接成一个，所以下面用括号分多行写，读起来更清楚。
SYSTEM_PROMPT = (
    "你是一个算术游戏玩家。每道题会给你几个数字和一个目标数，"
    "你要用上全部数字、每个数字恰好用一次，通过 + - * / 和括号算出目标数。"
    "只能使用给出的数字，不能使用其他数字。\n"
    "回答必须严格使用下面的格式：\n"
    "<reasoning>简短思考过程</reasoning><answer>只用数字和运算符组成的算式</answer>\n"
    "例如：<reasoning>6*3=18，18-7=11</reasoning><answer>6*3-7</answer>"
)


def build_messages(numbers: list[int], target: int) -> list[dict[str, str]]:
    """把一道题组装成对话消息：system 说明规则，user 给出题目。

    返回形如 [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}] 的列表，
    这是大模型对话的标准格式，01 不直接用，02 训练和 03 评测都会调用它，保证题目文字一致。
    """
    user_content = (
        f"可用数字：{', '.join(str(n) for n in numbers)}\n"
        f"目标：{target}\n"
        "请严格按格式作答：<reasoning>...</reasoning><answer>...</answer>"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def prompt_to_text(prompt: Any) -> str:
    """把 prompt 统一变成字符串。

    TRL 传给奖励函数的 prompt 可能是字符串，也可能是 [{"role":..,"content":..}] 消息列表，
    这里两种情况都兼容（isinstance 用来判断类型）。
    """
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        # 【语法】列表推导式 + 条件：只取消息列表里每个字典的 content 字段
        return "\n".join(str(m.get("content", "")) for m in prompt if isinstance(m, dict))
    return str(prompt)


def completion_to_text(completion: Any) -> str:
    """把 completion（模型回答）统一变成字符串。

    不同 TRL 版本里 completion 可能是：字符串 / {"role":"assistant","content":...} /
    [{"role":"assistant","content":...}] 消息列表，这里全部兼容。
    """
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    if isinstance(completion, list):
        return "".join(str(m.get("content", "")) for m in completion if isinstance(m, dict))
    return ""


def numbers_target_from_prompt(prompt_text: str) -> tuple[list[int], int] | None:
    """从题目文字里解析出 (数字列表, 目标)；解析不出来返回 None。

    这是判分时的“兜底方案”：正常情况训练框架会把 numbers、target 直接作为参数传进来，
    但不同 TRL 版本行为略有差异，所以再从题目文字里读一遍，保证判分不会失效。
    """
    # 【语法】r"..." 是原始字符串，里面的反斜杠不转义，写正则表达式时常用；
    # \d 表示数字，+ 表示 1 个或多个，re.search 只找第一个匹配。
    m_numbers = re.search(r"可用数字[：:]\s*([\d,，\s]+)", prompt_text)
    m_target = re.search(r"目标[：:]\s*(\d+)", prompt_text)
    if not m_numbers or not m_target:
        return None
    # re.findall 把所有连续数字抠成字符串列表，再逐个 int() 转成整数
    numbers = [int(x) for x in re.findall(r"\d+", m_numbers.group(1))]
    if not numbers:
        return None
    return numbers, int(m_target.group(1))


# ============================================================
# 四、规则判分：模型回答有没有格式、算式对不对
# ============================================================
# 【语法】re.compile 预编译正则：匹配 <answer> 和 </answer> 之间的内容；
# \s* 表示 0 个或多个空白，.*? 是非贪婪匹配，re.S 让点号 . 可以匹配换行。
_ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.S)


def extract_answer_expr(text: str) -> str:
    """从模型回答里抠出最后一个 <answer>...</answer> 里的算式；没有就返回空字符串。

    取最后一个是因为模型有时会先复述一遍格式说明，最后给的才是它真正的答案。
    """
    # findall 返回所有括号里匹配到的内容，组成一个列表
    matches = _ANSWER_TAG_RE.findall(text or "")
    return matches[-1].strip() if matches else ""  # [-1] 取最后一个；空列表时不会走到这里


def has_required_format(text: str) -> bool:
    """格式是否合格：同时出现 <reasoning>...</reasoning> 和 <answer>...</answer>。"""
    t = text or ""
    return "<reasoning>" in t and "</reasoning>" in t and bool(_ANSWER_TAG_RE.search(t))


# 只允许这几种语法树节点：四则运算、括号（括号只是分组，不产生节点）、负号、整数常量。
_ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub, ast.Load,
)


def use_numbers_in_expr(expr: str) -> list[int] | None:
    """检查算式是否只用了数字和 + - * / ( )，合法就返回算式里出现的数字列表，不合法返回 None。

    例："6*3-7" → 返回 [6, 3, 7]；"a+b"、"3**2"、"__import__('os')" → 返回 None。
    这里只做“语法检查”，不计算结果，计算交给 _safe_eval。
    """
    try:
        tree = ast.parse(expr, mode="eval")  # mode="eval" 表示按“一条表达式”来解析
    except SyntaxError:                      # 语法错误（比如括号不配对、空字符串）→ 不合法
        return None
    # ast.walk 会遍历语法树里的所有节点；只要出现一个不允许的节点就判不合法
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            return None
    numbers: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            # bool 在 Python 里也是 int 的子类（True==1），所以要单独排除；
            # 小数（如 3.5）也不允许出现，只接受整数。
            if isinstance(node.value, bool) or not isinstance(node.value, int):
                return None
            numbers.append(node.value)
    return numbers


def _safe_eval(node: ast.AST) -> Fraction | None:
    """递归计算语法树的值；遇到非法情况（除以 0、不认识的节点）返回 None。

    【语法】递归 = 函数自己调用自己：一个表达式树 = 一个运算节点 + 左右两个子表达式，
    先算出左右两边的值，再做运算，就是递归。
    用 Fraction（分数）计算，7/2 会保留成 7/2，判断"等于目标"时完全没有小数误差。
    """
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)  # Expression 只是外壳，真正的表达式在 .body 里
    if isinstance(node, ast.Constant):
        return Fraction(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):  # 负号，如 -(3)+7
        value = _safe_eval(node.operand)
        return None if value is None else -value
    if isinstance(node, ast.BinOp):
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:      # 除以 0 不合法
                return None
            return left / right
    return None


def check_answer(text: str, numbers: list[int], target: int) -> tuple[bool, str]:
    """规则判分：回答里的 <answer> 算式“算得对”才算答对。

    算得对 = 算式只含 + - * / 和整数、用到的数字与题目给的数字完全一致（个数、大小都一致，
    也就是每个数字恰好用一次）、且计算结果恰好等于目标。
    返回 (是否答对, 抽出来的算式)，第二个值方便打印到报告里做人工检查。
    """
    expr = extract_answer_expr(text)
    if not expr:
        return False, ""
    used = use_numbers_in_expr(expr)
    if used is None:
        return False, expr
    # sorted 排序后比较：不管模型按什么顺序使用数字，只要两边数字集合一致就算通过
    if sorted(used) != sorted(numbers):
        return False, expr
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return False, expr
    value = _safe_eval(tree)
    return (value is not None and value == Fraction(target)), expr


# ============================================================
# 五、环境与模型准备
# ============================================================
def print_env() -> None:
    """打印当前 Python、PyTorch、显卡信息，方便确认“有没有用上 GPU”。"""
    import platform  # 延迟导入：只有调用这个函数时才需要

    import torch     # PyTorch 深度学习框架

    print(f"Python  : {platform.python_version()}")
    print(f"PyTorch : {torch.__version__}")
    if torch.cuda.is_available():
        # get_device_name(0) 取第 0 块显卡的名字；total_memory 单位是字节，/ 1024**3 换成 GB
        name = torch.cuda.get_device_name(0)
        gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        print(f"CUDA    : 可用，显卡 {name}（约 {gb:.0f} GB 显存）")
    else:
        print("CUDA    : 不可用，将使用 CPU（训练会非常慢，只适合验证流程）")


def pick_device(cfg: dict[str, Any]) -> str:
    """把配置里的 device（auto / cuda / cpu）解析成实际要用的 "cuda" 或 "cpu"。"""
    import torch  # 延迟导入

    want = str(cfg.get("device", "auto")).lower()  # .get(键, 默认值)：键不存在就用默认值
    if want == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if want == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "config.yaml 里 device 写了 cuda，但本机没有可用的 CUDA。\n"
            "请检查：1) 是否装了 NVIDIA 版 torch（CUDA 不可用往往是装成了 CPU 版）；2) 是否把 device 改回 auto。"
        )
    return want


def ensure_local_model(cfg: dict[str, Any]) -> str:
    """返回本地模型目录；本地没有就从 ModelScope 下载（国内下载更快）。"""
    local = resolve(cfg["model"]["local_dir"])
    # config.json 是模型目录的标志文件，存在就认为模型已经下载好了
    if (local / "config.json").exists():
        return str(local)
    print(f"本地未找到模型，开始从 ModelScope 下载：{cfg['model']['name']}")
    from modelscope import snapshot_download  # 同样延迟导入，用不到就不需要装

    local.parent.mkdir(parents=True, exist_ok=True)
    return str(snapshot_download(cfg["model"]["name"], local_dir=str(local)))
