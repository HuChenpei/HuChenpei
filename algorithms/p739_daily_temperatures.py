"""LeetCode 739. 每日温度（Hot 100）

题目：
    给一个温度数组，返回每一天「还要等几天才会出现更高温度」，等不到则为 0。
    例：[73,74,75,71,69,72,76,73] → [1,1,4,2,1,1,0,0]

题意翻译：对每个 i，找最小的 j > i 使得 T[j] > T[i]，答案是 j - i。

两种解法，差别在「谁来记住那些还没找到答案的下标」。

① 暴力：每个 i 往后扫 —— O(n²)，n=10^5 会超时
② 单调栈：维护「还没找到更高温度的下标」，栈内温度从栈底到栈顶递减 —— O(n)

单调栈为什么对：
    · 栈里存的是**下标**（不是温度），因为答案要的是「差几天」
    · 遍历到 i 时，只要栈顶那天的温度比 T[i] 低，它的答案就是 i - 栈顶
      —— 因为 i 是它右边第一个更高的温度（这是单调栈的核心不变量）
    · 弹掉它，继续比新的栈顶；比不动了就把 i 压进去

一句话记住：**栈里是"还在排队等答案的人"，从底到顶温度递减；
          新来的更高温度会把队尾比他低的全部结账。**

复杂度：
    时间 O(n)  每个下标最多入栈一次、出栈一次
    空间 O(n)  最坏情况（温度单调递减）整个数组都留在栈里

面试追问：
    Q: 为什么用单调递减栈，不是递增？
    A: 我们要找"右边第一个更大"，所以栈里保持"还没被更大值解决的"，从底到顶递减——
       遇到更大的就结账。找"右边第一个更小"则换成递增栈。

    Q: 和「接雨水」的单调栈有什么区别？
    A: 接雨水是算面积，出栈时要看左右两边的高度取较小值；本题只关心"距离"。
       栈的骨架一样，结算公式不同。
"""

from typing import List


class Solution:
    def dailyTemperatures(self, temperatures: List[int]) -> List[int]:
        """单调栈：栈内存下标，温度从栈底到栈顶递减。"""
        n = len(temperatures)
        answer = [0] * n
        stack = []                      # 存下标，对应温度递减

        for i, t in enumerate(temperatures):
            # 当前温度比栈顶那天的温度高 → 栈顶那天等到答案了
            while stack and temperatures[stack[-1]] < t:
                prev = stack.pop()
                answer[prev] = i - prev
            stack.append(i)

        # 循环结束后还在栈里的，说明右边没有更高温度，答案保持 0
        return answer

    def dailyTemperaturesBrute(self, temperatures: List[int]) -> List[int]:
        """暴力版：只用来做交叉验证，不要写进面试。O(n²)。"""
        n = len(temperatures)
        answer = [0] * n
        for i in range(n):
            for j in range(i + 1, n):
                if temperatures[j] > temperatures[i]:
                    answer[i] = j - i
                    break
        return answer


# ============================================================ 自测
def main():
    sol = Solution()

    cases = [
        ([73, 74, 75, 71, 69, 72, 76, 73], [1, 1, 4, 2, 1, 1, 0, 0]),
        ([30, 40, 50, 60], [1, 1, 1, 0]),          # 单调递增
        ([30, 60, 90], [1, 1, 0]),
        ([90, 80, 70], [0, 0, 0]),                 # 单调递减：全 0
        ([50], [0]),                               # 单元素
        ([50, 50, 51], [2, 1, 0]),                 # 相等不算"更高"
    ]

    for i, (inp, expect) in enumerate(cases, 1):
        got = sol.dailyTemperatures(inp)
        ok = got == expect
        print(f"[{'PASS' if ok else 'FAIL'}] case{i}: {inp} → {got}  (期望 {expect})")

    # 与暴力版随机对照 300 组
    import random
    random.seed(0)
    for _ in range(300):
        n = random.randint(1, 40)
        arr = [random.randint(30, 100) for _ in range(n)]
        a = sol.dailyTemperatures(arr)
        b = sol.dailyTemperaturesBrute(arr)
        assert a == b, f"两实现不一致: {arr}\n单调栈={a}\n暴力={b}"
    print("[PASS] 随机对照 300 组：单调栈与暴力解一致")

    # 规模验证：10^5 数据，单调栈应在毫秒级
    import time
    big = [random.randint(30, 100) for _ in range(100_000)]
    t0 = time.perf_counter()
    sol.dailyTemperatures(big)
    print(f"[INFO] n=100000 单调栈耗时 {(time.perf_counter() - t0) * 1000:.1f} ms")


if __name__ == "__main__":
    main()