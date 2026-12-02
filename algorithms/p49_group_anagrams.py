"""LeetCode 49. 字母异位词分组（Hot 100）

题目：
    给一个字符串数组，把互为「字母异位词」的字符串分到同一组。
    异位词 = 字母种类和数量完全相同，只是顺序不同。
    例：["eat","tea","tan","ate","nat","bat"]
        → [["eat","tea","ate"], ["tan","nat"], ["bat"]]

核心问题：怎么给「一组异位词」定义一个统一的 key？

三种 key 的构造方式，复杂度依次下降：

┌──────────────┬─────────────────────┬──────────────┬──────────────────────┐
│ 方案          │ key 长什么样          │ 单串耗时      │ 说明                  │
├──────────────┼─────────────────────┼──────────────┼──────────────────────┤
│ ① 排序        │ ''.join(sorted(s))  │ O(k log k)   │ 最直观，异位词排序后相同 │
│ ② 计数        │ tuple(26 个计数)     │ O(k)         │ 常数大，k 越大越划算     │
│ ③ 质数乘积    │ 各字母映射到质数后相乘  │ O(k)         │ 会溢出，别在面试写       │
└──────────────┴─────────────────────┴──────────────┴──────────────────────┘

为什么「排序」能当 key：
    异位词的定义就是「同样的字母集合」，排序后字母集合相同的串必然得到同一个结果。
    这是把「多对一」映射成「一对一」的经典手法：**找一个归一化函数**。

复杂度（排序法）：
    时间 O(n · k log k)  n = 字符串个数，k = 最长串长度
    空间 O(n · k)        存所有字符串

面试追问会问什么：
    Q: k 很大（比如 1000）时排序就贵了，怎么办？
    A: 换计数法，O(n·k)；再进一步可以用 26 维计数向量做 key，但 Python 里
       tuple 的哈希比字符串略慢，实际要看数据规模，别背结论。

    Q: 为什么不用质数乘积？
    A: 理论上可以（算术基本定理保证唯一性），但 26 个质数乘起来会溢出，
       而且面试官会追问溢出处理，不如直接用计数。
"""

from collections import defaultdict
from typing import List


class Solution:
    def groupAnagrams(self, strs: List[str]) -> List[List[str]]:
        """排序法：把每个串排序后的结果当 key。

        用 defaultdict(list) 而不是 dict + if 判断，少一层分支，也更像工程代码。
        """
        groups = defaultdict(list)
        for s in strs:
            key = "".join(sorted(s))       # 归一化：异位词在这里会撞到一起
            groups[key].append(s)
        return list(groups.values())

    def groupAnagramsByCount(self, strs: List[str]) -> List[List[str]]:
        """计数法：key 是 26 个字母的出现次数。

        比排序快一个 log k，但每次都要建 26 长度的数组，k 小时反而更慢。
        面试里可以作为「如果 k 很大」的补充方案。
        """
        groups = defaultdict(list)
        for s in strs:
            counts = [0] * 26
            for ch in s:
                counts[ord(ch) - ord("a")] += 1
            groups[tuple(counts)].append(s)   # list 不能当 key，必须转 tuple
        return list(groups.values())


# ============================================================ 自测
def _normalize(groups):
    """把结果统一成可比较的形式（组内排序 + 组间排序），避免顺序差异误判。"""
    return sorted(sorted(g) for g in groups)


def main():
    sol = Solution()

    cases = [
        (["eat", "tea", "tan", "ate", "nat", "bat"],
         [["bat"], ["nat", "tan"], ["ate", "eat", "tea"]]),
        ([""], [[""]]),
        (["a"], [["a"]]),
        (["ab", "ba", "abc", "cba", "bac", "xx"],   # 混合长度
         [["ab", "ba"], ["abc", "bac", "cba"], ["xx"]]),
    ]

    for i, (inp, expect) in enumerate(cases, 1):
        got = sol.groupAnagrams(inp)
        got2 = sol.groupAnagramsByCount(inp)
        ok = _normalize(got) == _normalize(expect) == _normalize(got2)
        print(f"[{'PASS' if ok else 'FAIL'}] case{i}: {inp} → {got}")

    # 两个实现必须一致（互相对照，比只对标准答案更能发现边界 bug）
    import random
    random.seed(0)
    for _ in range(200):
        words = ["".join(random.choices("abcd", k=random.randint(1, 5)))
                 for _ in range(random.randint(1, 8))]
        a = _normalize(sol.groupAnagrams(words))
        b = _normalize(sol.groupAnagramsByCount(words))
        assert a == b, f"两实现不一致: {words}"
    print("[PASS] 随机对照 200 组：排序法与计数法结果一致")


if __name__ == "__main__":
    main()