"""desensitize.py —— 可逆脱敏：把敏感信息换成占位符，模型处理完再还原

核心思想（一句话）：
    不是"把敏感词删掉"，而是"换成占位符，让模型仍然看得懂结构"，
    处理完再用本地映射表换回来 —— 这样 AI 拿到的内容够用，而真名从未离开本机。

三段式流程：
    原文 ──脱敏──→ 占位符文本 ──送给模型──→ 处理结果 ──还原──→ 最终成稿
    （本地）                              （本地映射表，不传给任何服务）

跑法：
    .\\.venv\\Scripts\\python.exe desensitize.py
"""

import json
import re
from pathlib import Path

# ================================================================ 规则
# 顺序很重要：长的规则放前面，否则「中国能源建设集团广东省电力设计研究院」
# 会被「中国」这类短规则先切掉，留下半截残句。
RULES = [
    # 身份证 / 统一社会信用代码 / 电话号码
    ("IDCARD", re.compile(r"\d{17}[\dXx]")),
    ("CREDIT", re.compile(r"[0-9A-HJ-NPQRTUWXY]{18}")),
    ("PHONE",  re.compile(r"1[3-9]\d{9}")),
    # 单位名称
    #   坑 ①：前缀必须**贪婪** `{2,40}`，非贪婪会让「中国能源建设集团」先命中「集团」，
    #          把「广东省电力设计研究院有限公司」拆成三段，模型就以为这是三个单位。
    #          贪婪 + 回溯会吃到最长的那一串，正好是完整机构名。
    #   坑 ②：字符集要排除标点/冒号/换行，否则会跨句吞掉下一行内容。
    ("ORG", re.compile(
        r"[一-龥（）()·]{2,40}"
        r"(?:有限责任公司|股份有限公司|有限公司|研究院|设计院|集团|公司|学院|大学|管理局|委员会|事务所)")),
    # 金额：带单位的中文金额（保留数量级，模型仍能算总数）
    ("AMOUNT", re.compile(r"\d+(?:\.\d+)?\s*(?:亿元|万元|元|亿|万)")),
    # 项目/文件编号：坑 ③ 字符集要能覆盖 《》 和引号，否则会截断成半句
    ("DOCNO", re.compile(r"(?:附件|编号|文号)[：: ]?[^\n，。；]{0,40}")),
]

# 人名：正则写不出来，必须靠「名单」或 NER 模型
#   · 名单法：从参与人员名单、通讯录里读 → 精确、零误伤（演示用这个）
#   · NER：HanLP / pkuseg 的 PERSON 标签 → 覆盖面广但会误判
PERSON_NAMES = ["梁皓"]


class Desensitizer:
    """一个会话内的双向映射。同一实体全文永远用同一个占位符。

    ⚠️ 为什么必须"同一个实体同一个占位符"：
        如果「张三」在第一段是 <PERSON_1>、第三段是 <PERSON_7>，
        模型会以为这是七个人，摘要就会写"共有七名相关人员" —— 直接错。
    """

    def __init__(self):
        self.forward = {}      # 原文 → 占位符
        self.backward = {}     # 占位符 → 原文
        self.counter = {}

    def _placeholder(self, kind):
        i = self.counter.get(kind, 0) + 1
        self.counter[kind] = i
        return f"<{kind}_{i}>"

    def mask(self, text):
        # 人名先处理：名单法最可靠，避免被 ORG 之类的规则抢先切碎
        for name in sorted(PERSON_NAMES, key=len, reverse=True):
            if not name or name not in text:
                continue
            if name not in self.forward:
                ph = self._placeholder("PERSON")
                self.forward[name] = ph
                self.backward[ph] = name
            text = text.replace(name, self.forward[name])

        for kind, pattern in RULES:
            def _sub(m):
                raw = m.group(0)
                if raw in self.forward:
                    return self.forward[raw]
                ph = self._placeholder(kind)
                self.forward[raw] = ph
                self.backward[ph] = raw
                return ph
            text = pattern.sub(_sub, text)
        return text

    def restore(self, text):
        for ph, raw in self.backward.items():
            text = text.replace(ph, raw)
        return text

    def dump_map(self):
        return {"forward": self.forward, "backward": self.backward}


# ================================================================ 演示
SAMPLE = """阳江市充电基础设施发展“十五五”规划编制申报书

负责单位：中国能源建设集团广东省电力设计研究院有限公司
负责人：梁皓     联系电话：18054225128
统一社会信用代码：914401011904321294

一、编制意义
受阳江市发展和改革局委托，编制组于 2026 年 7 月启动本项工作。经测算，
全市 2026—2030 年需新增公共充电桩约 3200 个，总投资约 4.6 亿元。
参考附件2《阳江市充电基础设施发展“十五五”规划编制申报书》的格式要求。

二、总体目标
到 2030 年，建成覆盖全市的充电服务网络，车桩比不高于 3:1。
"""


def main():
    d = Desensitizer()
    masked = d.mask(SAMPLE)

    print("=" * 76)
    print("① 原始文本（本地）")
    print("=" * 76)
    print(SAMPLE[:220] + "...")

    print("\n" + "=" * 76)
    print("② 脱敏后（这份才可以送进模型）")
    print("=" * 76)
    print(masked[:400] + "...")

    print("\n" + "=" * 76)
    print("③ 映射表（只在本地，绝不外传）")
    print("=" * 76)
    for k, v in list(d.dump_map()["backward"].items())[:8]:
        print(f"  {k:<14} ← {v}")

    # 模拟模型返回：它只会看到占位符，还原时原样出现
    fake_answer = ("根据 <ORG_1> 提交的材料，本项目由 <ORG_2> 委托，编制期为 2026 年 7 月起。"
                   "全市需新增公共充电桩约 3200 个，总投资约 <AMOUNT_1>，到 2030 年车桩比不高于 3:1。")

    print("\n" + "=" * 76)
    print("④ 模型返回（它眼里只有占位符）")
    print("=" * 76)
    print(fake_answer)

    print("\n" + "=" * 76)
    print("⑤ 还原成最终成稿（本地完成）")
    print("=" * 76)
    print(d.restore(fake_answer))

    out = Path(__file__).resolve().parent / "data" / "desensitize_demo_map.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(d.dump_map(), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n映射表已落盘：{out}")
    print("""
要点回顾：
  · 脱敏的目标不是「删掉」，是「换成占位符」—— 保留结构，模型才读得懂
  · 同一实体全文同一个占位符 —— 否则模型会把它当成不同的人/单位
  · 长规则先匹配 —— 否则「广东省电力设计研究院」会被「广东省」先切碎
  · 映射表是新产生的敏感资产 —— 要单独保管，别跟着 prompt 一起发出去""")

    # ---------------- 自测：可逆性 ----------------
    ok = d.restore(masked) == SAMPLE
    print(f"\n[自测] 脱敏→还原 是否完全一致：{'是' if ok else '否'}")


if __name__ == "__main__":
    main()
