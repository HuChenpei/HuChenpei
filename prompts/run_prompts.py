"""run_prompts.py —— 把 prompts/*.md 当成「可执行的契约」跑起来

跑法（在 starter 目录下）：
    .\\.venv\\Scripts\\python.exe prompts\\run_prompts.py                # 跑三个内置用例
    .\\.venv\\Scripts\\python.exe prompts\\run_prompts.py extract "文本"  # 抽一条
    .\\.venv\\Scripts\\python.exe prompts\\run_prompts.py classify "文本"
    .\\.venv\\Scripts\\python.exe prompts\\run_prompts.py generate "产品：…"

这个文件要回答一个问题：
    「prompt 写完了，怎么知道它到底行不行？」

答案是：给它配一个**校验器**。三种场景三种契约，三种校验方式：

    extract  → contract: json      → json.loads + Pydantic 校验字段类型
    classify → contract: label     → 断言输出在标签集合里
    generate → contract: markdown  → 检查小节结构、字数、禁用词

校验失败不是重跑一遍，而是**把错误回填给模型让它自己改**（和你 agent_loop.py 里
把工具错误回填给模型是同一个思路）。
"""

import json
import re
import sys
from pathlib import Path

# 让 `python prompts/run_prompts.py` 也能 import 到上一级的 common.py
STARTER_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(STARTER_DIR))

from common import chat, text_of  # noqa: E402
from pydantic import BaseModel, field_validator  # noqa: E402

PROMPT_DIR = Path(__file__).resolve().parent

MAX_RETRY = 2

CITY_WHITELIST = {"北京", "上海", "广州", "深圳", "杭州", "成都", "武汉", "南京", "远程"}
LABELS = {"售后", "投诉", "咨询", "其他"}
BANNED_WORDS = [
    "极致", "颠覆", "赋能", "革命性", "行业领先",
    "遥遥领先", "天花板", "YYDS",
]


# ================================================================ 模板加载
def load(scene: str) -> dict:
    """读 prompts/<scene>_v1.md，拆出「--- 包围的头部」和「正文（system prompt）」。

    头部只是元信息（版本、温度、契约类型），正文才是真正发给模型的 system prompt。
    外面套一层头部的好处：换版本不改代码，改文件名就行。
    """
    path = PROMPT_DIR / f"{scene}_v1.md"
    raw = path.read_text(encoding="utf-8")

    m = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", raw, re.S)
    if not m:
        raise SystemExit(f"{path.name} 缺少 --- 头部。头部格式见 prompts/README.md")

    header = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            header[k.strip()] = v.strip()

    header["body"] = m.group(2).strip()
    header["temperature"] = float(header.get("temperature", 0.2))
    header.setdefault("input_tag", "text")
    header.setdefault("contract", "label")
    return header


# ================================================================ 三种校验器
class JobInfo(BaseModel):
    """信息抽取的契约。字段写在这里 = 程序能依赖它，而不是依赖模型的自觉。"""

    name: str | None = None
    years: int | None = None
    skills: list[str] = []
    city: str | None = None
    city_raw: str | None = None
    remote_ok: bool = False

    @field_validator("city")
    @classmethod
    def city_must_be_known(cls, v):
        if v is not None and v not in CITY_WHITELIST:
            raise ValueError(f"city 只能是 {sorted(CITY_WHITELIST)} 或 null，拿到 {v!r}")
        return v


def parse_json_loose(text: str):
    """模型极爱加 ```json 围栏或前后废话，这里把 JSON 抠出来。"""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        text = text[start : end + 1]
    return json.loads(text)


def check_json(raw: str):
    return JobInfo(**parse_json_loose(raw))


def check_label(raw: str):
    label = raw.strip().strip("。.!！\"'` ")
    if label not in LABELS:
        raise ValueError(f"只能输出 {sorted(LABELS)} 之一，拿到 {label!r}")
    return label


def check_markdown(raw: str):
    """生成类的校验没法「断言正确」，只能断言**形状**。

    这是生成任务和抽取任务最大的区别：
    抽取有唯一正确答案，生成只有边界条件。所以校验的是约束，不是内容。
    """
    problems = []

    for heading in ("### 标题", "### 正文", "### 三个卖点"):
        if heading not in raw:
            problems.append(f"缺少小节 {heading}")

    m = re.search(r"### 正文\s*\n(.+?)(?=\n###|$)", raw, re.S)
    if not m:
        problems.append("找不到正文段")
    else:
        body = m.group(1).strip()
        n = len(re.findall(r"[\u4e00-\u9fa5]", body))
        if not (80 <= n <= 120):
            problems.append(f"正文字数 {n}，要求 80–120")

    hits = [w for w in BANNED_WORDS if w in raw]
    if hits:
        problems.append(f"出现禁用词 {hits}")

    section = raw.split("### 三个卖点")[-1] if "### 三个卖点" in raw else ""
    points = [l for l in section.splitlines() if re.match(r"^\s*\d+\.", l)]
    if len(points) != 3:
        problems.append(f"卖点应为 3 条，实际 {len(points)} 条")

    if problems:
        raise ValueError("；".join(problems))
    return {"sections": 3, "points": 3}


CHECKERS = {"json": check_json, "label": check_label, "markdown": check_markdown}


# ================================================================ 跑
def run(scene: str, text: str, show_raw: bool = True):
    tpl = load(scene)
    checker = CHECKERS[tpl["contract"]]
    tag = tpl["input_tag"]

    messages = [
        {"role": "system", "content": tpl["body"]},
        {"role": "user", "content": f"<{tag}>\n{text}\n</{tag}>"},
    ]

    for attempt in range(1, MAX_RETRY + 1):
        extra = {"response_format": {"type": "json_object"}} if tpl["contract"] == "json" else {}
        msg = chat(messages, temperature=tpl["temperature"], **extra)
        raw = text_of(msg)

        try:
            value = checker(raw)
        except Exception as e:  # noqa: BLE001
            print(f"  [第 {attempt} 次] ❌ 校验失败：{e}")
            if attempt == MAX_RETRY:
                if show_raw:
                    print(f"  最后一次原始输出：\n{raw[:400]}")
                return None, raw
            # 把错误回填，让它自己改 —— 和工具失败回填是同一个套路
            messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": f"上一次输出没通过校验：{e}\n请严格按要求的格式重新输出，不要解释。",
            })
            continue

        if show_raw:
            print(f"  ✅ 通过校验（第 {attempt} 次）")
        return value, raw

    return None, ""


# ================================================================ 内置用例
DEMOS = {
    "extract": [
        ("常规：字段齐全",
         "李雷，做后端开发三年多了，主要用 Python 和 Go，也写点 SQL。人现在在杭州，接受远程。目前在看机会。"),
        ("边界：城市不在白名单（佛山）+ 没有姓名",
         "做前端的，两年多，React 和 TS，坐标佛山，可以远程。"),
        ("极端：几乎没有信息",
         "招个后端，语言不限，待遇面议。"),
    ],
    "classify": [
        ("售后 + 情绪强烈（应判售后，不是投诉）",
         "这个耳机左耳没声音了，我要退货，你们太离谱了"),
        ("投诉（没有具体商品问题）",
         "你们客服昨天说今天一定回复，到现在没人理我"),
        ("优先级冲突：既投诉又售后（应按 售后 > 投诉）",
         "我买的那台机器坏了，而且你们客服态度恶劣，我要投诉"),
    ],
    "generate": [
        ("正常 brief",
         "产品：降噪耳机，参数：单次续航 8 小时、重量 42g、降噪深度 35dB。价格 299 元。"),
        ("缺参数（不许编数字）",
         "产品：便携榨汁杯，参数：容量 350ml。其他待定。"),
    ],
}


def main():
    args = sys.argv[1:]

    if args and args[0] in DEMOS:
        scene = args[0]
        if len(args) > 1:
            print(f"[{scene}] 输入：{args[1]}")
            value, _ = run(scene, args[1])
            print(f"  结果：{value}")
            return
        for title, text in DEMOS[scene]:
            print("=" * 66)
            print(f"[{scene}] {title}")
            print("=" * 66)
            print(f"输入：{text}")
            value, raw = run(scene, text)
            print(f"结果：{value}\n")
        return

    for scene, cases in DEMOS.items():
        tpl = load(scene)
        print("=" * 66)
        print(f"模板 {scene}_v1.md   契约={tpl['contract']}   温度={tpl['temperature']}")
        print("=" * 66)
        for title, text in cases:
            print(f"\n--- {title}")
            print(f"输入：{text}")
            value, raw = run(scene, text)
            print(f"结果：{value}")


if __name__ == "__main__":
    main()
