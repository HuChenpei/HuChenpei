# prompts/ —— 三条可执行的 prompt 契约

> 这里的每一份 `.md` 都不是"聊天用的提示词"，是**函数签名**：
> `f(输入文本) -> 固定结构的输出`。调用方是程序，不是人。
>
> 所以判断一份模板好不好，不看它读起来顺不顺，看这个：
> **换一个输入，输出还能被程序直接消费吗？字段还在吗？缺失值有约定吗？**

---

## 三份模板，三种契约

| 文件 | 场景 | 契约 | 校验方式 | 温度 |
|---|---|---|---|---|
| `extract_v1.md` | 信息抽取 | `json` | `json.loads` + Pydantic 字段校验 | 0.0 |
| `classify_v1.md` | 分类 | `label` | 断言输出 ∈ {售后, 投诉, 咨询, 其他} | 0.0 |
| `generate_v1.md` | 生成 | `markdown` | 检查小节结构 / 字数 / 禁用词 / 卖点条数 | 0.8 |

**为什么要分三种契约**——因为它们对应三种完全不同的"对"：

- **抽取**：有唯一正确答案。错了就是错了，可以断言。
- **分类**：答案在有限集合里。可以对集合断言。
- **生成**：没有唯一答案，**只能约束形状**（长度、结构、禁词）。这就是生成任务校验难的根源。

顺带注意温度：抽取和分类是**收敛任务**，温度 0 保证同一输入同一输出；生成是**发散任务**，0.8 才有变化。

---

## 模板文件的结构

```markdown
---
name: extract          # 文件名前缀，必须一致
version: v1            # 改规则就升 v2，别原地改（否则没法回滚对比）
scene: 信息抽取         # 给自己看的说明
contract: json         # json | label | markdown，决定用哪个校验器
temperature: 0.0
input_tag: text        # 用户输入会被包成 <text>...</text>
---
（以下是真正的 system prompt，六段式）

## 任务
## 规则
## 输出格式
## 示例
## 兜底
```

`---` 包围的部分只是**元信息**，不会发给模型。真正的 system prompt 是下面整段正文。

**为什么把示例放在 system prompt 里而不是 user 消息里**：示例是"标准"，不是"这一条的数据"。放 system 里它每一轮都在，模型不会把示例误当成要处理的内容。

---

## 怎么跑

```powershell
cd D:\learning\starter

# 跑全部三个模板的内置用例
.\.venv\Scripts\python.exe prompts\run_prompts.py

# 只跑某个场景
.\.venv\Scripts\python.exe prompts\run_prompts.py extract "某段招聘文本"
.\.venv\Scripts\python.exe prompts\run_prompts.py classify "我买的耳机坏了"
.\.venv\Scripts\python.exe prompts\run_prompts.py generate "产品：…，参数：…"
```

---

## 校验失败怎么办：回填，不是重试

`run_prompts.py` 里最关键的不是校验器，是这段：

```python
except 校验失败 as e:
    messages.append({"role": "assistant", "content": 上次的坏输出})
    messages.append({"role": "user", "content": f"上一次没过校验：{e}\n请按格式重来"})
```

**重跑一遍**是把希望寄托在随机性上；**回填错误**是让模型知道具体错在哪。这两种做法在真实项目里差着一个数量级的稳定性。

这和 `agent_loop.py` 里把工具错误回填给模型，是同一个思路——你已经写过一遍了。

---

## 加一份新模板（4 步）

1. 复制任意一个 `xxx_v1.md`，改名成 `你的场景_v1.md`
2. 改头部：`name`、`scene`、`contract`、`temperature`
3. 改正文六段：任务 / 规则 / 输出格式 / 示例 / 兜底
4. 在 `run_prompts.py` 里：给 `contract` 加一个 `check_xxx()` 校验器，并注册到 `CHECKERS`

**规则 3 是门槛**：如果你的"规则"里出现了形容词（"要专业"、"要生动"、"要准确"），那不是规则，是愿望。规则必须是能被程序或人检验的句子，比如"正文 80–120 个汉字"。

---

## 已知限制（别自欺）

- `generate` 的校验只能保证**形状**，不能保证**质量**。文案好不好仍然要人看。所以生成类的评测要另做（W4 的评测报告会讲）。
- `classify` 的标签集写死在两个地方（模板的标签定义表 + `run_prompts.py` 的 `LABELS`）。改标签要同时改两处，这是个隐患——真实项目里应该从一处读取。
- 三个模板都只跑了 10 条以内的人工用例。**样本量不够，不能下结论**"准确率 90%"。要下这个结论，得先有 W4 的评测集。
