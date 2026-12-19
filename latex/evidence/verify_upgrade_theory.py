"""离线检查英文稿第 VI 节的解析推导，不导入仿真器，不产生新的实验样本。

所有算例均用有理数，覆盖截止时刻与释放重合、零时刻即可使用、无替代路、
候选捕获失败、两个符号的传输收益以及相互依赖的释放。有限算例只能发现
推导或数值中的错误，普遍性仍由正文的证明保证。
"""

from fractions import Fraction as Q
from itertools import product


def average(law, function):
    """law 为有限分布的 (时刻, 概率) 列表。若概率和不为一，直接报错。"""
    assert sum(p for _, p in law) == 1 and all(p >= 0 for _, p in law)
    return sum(p * function(t) for t, p in law)


def two_points(left, right, mean):
    """在给定端点上构造精确达到均值的两点分布，均值可与端点重合。"""
    assert left <= mean <= right and left < right
    p = (mean - left) / (right - left)
    return [(left, 1 - p), (right, p)]


def best_wait(law, detour):
    """分别通过逐状态代价和生存函数分段求积复核最优等待。

    两个相邻质量点之间，继续等待的成本对截止时间单调不降，所以只需
    检查 0 与所有质量点。仍加入各区间中点，以核对含离散跳跃时的积分。
    None 表示没有备用路，需一直等到资源被释放，避免出现无穷大乘零。
    """
    if detour is None:
        return average(law, lambda u: u)
    knots = sorted({Q(0), *(u for u, _ in law)})
    midpoints = [(a + b) / 2 for a, b in zip(knots, knots[1:])]
    costs = {}
    for s in knots + midpoints:
        direct = average(law, lambda u: min(u, s) + detour * (u > s))
        grid = sorted({s, *(u for u in knots if u <= s)})
        area = sum((b - a) * average(law, lambda u: u > a) for a, b in zip(grid, grid[1:]))
        assert direct == area + detour * average(law, lambda u: u > s)
        costs[s] = direct
    answer = min(costs.values())
    assert answer == min(costs[t] for t in knots)
    return answer


def check_wait_bounds():
    """核查先知界、固定释放误差界和仅凭均值与范围可得到的最紧上下界。"""
    checked = 0
    # 三点分布覆盖两点极值分布与内点含质量的情形。端点可有零概率。
    for left, length in product(map(Q, [0, 1, 4]), map(Q, [1, 3, 8])):
        right = left + length
        for a, b in product(range(5), repeat=2):
            if a + b > 4:
                continue
            law = [(left, Q(a, 4)), (left + length / 2, Q(b, 4)), (right, Q(4 - a - b, 4))]
            mu = average(law, lambda u: u)
            for d in (None, Q(0), Q(1, 2), Q(2), Q(3), Q(6), Q(14)):
                m = best_wait(law, d)
                if d is None:
                    low = high = clairvoyant = mu
                else:
                    slope = min(1, d / length)
                    low = min(d, left + slope * (mu - left))
                    high = min(mu, d)
                    clairvoyant = average(law, lambda u: min(u, d))
                assert clairvoyant <= m <= high and low <= m
                # 相同均值下，两端点上的分布和常数分布应分别达到下界和上界。
                assert best_wait(two_points(left, right, mu), d) == low
                assert best_wait([(mu, Q(1))], d) == high
                for proxy in (Q(0), left, mu, right, right + 2):
                    predicted = proxy if d is None else min(proxy, d)
                    assert abs(m - predicted) <= average(law, lambda u: abs(u - proxy))
                checked += 1
    return checked


def check_acquisition():
    """按真实传输分段计算成本，再核对条件成功均值、CDF 积分和上下界。

    失败质量单独计入，它既不贡献时间节省，也不进入成功条件下的均值。
    刻意覆盖候选尚未建好时原流就传完、条件均值晚于完工和负成本收益。
    """
    checked = 0
    for window, cutoff in ((Q(10), Q(5)), (Q(10), Q(10)), (Q(15), Q(4))):
        for prob, a, b in product((Q(1, 4), Q(1)), range(5), range(5)):
            if a + b > 4:
                continue
            law = [(Q(0), Q(a, 4)), (window / 2, Q(b, 4)), (window, Q(4 - a - b, 4))]
            ready = average(law, lambda x: x)
            grid = sorted({Q(0), cutoff, *(x for x, _ in law if x < cutoff)})
            area = sum((v - u) * prob * average(law, lambda x: x <= u) for u, v in zip(grid, grid[1:]))
            assert area == prob * average(law, lambda x: max(0, cutoff - x))
            low, high = prob * max(0, cutoff - ready), prob * cutoff * (1 - ready / window)
            assert low <= area <= high
            assert high == prob * average(two_points(Q(0), window, ready), lambda x: max(0, cutoff - x))
            for ks, kp in ((Q(3, 5), Q(3, 5)), (Q(1), Q(2)), (Q(1), Q(3))):
                rho = Q(1, 2)
                # 按每个成功时刻的实际传输段相加，失败则全程保持原路。
                cost = prob * average(law, lambda x: ks * min(x, cutoff)
                                      + kp * rho * max(0, cutoff - x)) + (1 - prob) * ks * cutoff
                kappa = ks - rho * kp
                assert ks * cutoff - cost == kappa * area
                # 任一传输系数符号下，取两端点乘积的较小/较大者。
                lo, hi = sorted((kappa * low, kappa * high))
                assert lo <= ks * cutoff - cost <= hi
                checked += 1
    return checked


def check_examples():
    """核对相同局部节省、不同同伴损失的反例，以及完工后共同释放的反例。"""
    assert (1 - Q(1, 2)) * (12 - 2) == 5
    gain = (Q(3, 5) - Q(1, 2) * Q(3, 5)) * (12 - 2)
    assert [gain - min(7, d) for d in (1, 6)] == [2, -3]
    # 以 2/5 的概率升级时，错失收益和多付等待成本正好相等。
    assert (1 - Q(2, 5)) * 2 == Q(2, 5) * 3 == Q(6, 5)
    rho, remaining = Q(1, 5), Q(10)
    values = []
    for law in (two_points(Q(1), Q(9), Q(5)), [(Q(5), Q(1))]):
        releases = [(rho * remaining + (1 - rho) * x, p) for x, p in law]
        ready = average(law, lambda x: x)
        assert (1 - rho) * (remaining - ready) == 4
        assert min(ready + rho * remaining, 6) == 6
        assert average(releases, lambda u: u) == 6
        focal = (Q(13, 10) - rho * Q(3, 5)) * (remaining - ready)
        assert focal == Q(59, 10)
        values.append(focal - best_wait(releases, Q(6)))
    assert values == [Q(1, 10), -Q(1, 10)]


def check_prefix_difference():
    """用一个手算决策树核对有限时域差额的方向和分母，不执行任何路由策略。

    原规则直接以 11 结束。第一次改写动作后，以 1/3 的概率付 2 后再到分支甲，
    以 2/3 的概率付 5 后到乙。甲有第二次改写，后续成本从 9 改为 4。
    乙的后续成本恒为 3。两条支路决策数不同，甲与乙的概率不能等权处理。
    """
    first = 11 - (Q(1, 3) * (2 + 9) + Q(2, 3) * (5 + 3))
    second = 9 - 4
    overrides = 1 + Q(1, 3)
    difference = 11 - (Q(1, 3) * (2 + 4) + Q(2, 3) * (5 + 3))
    assert difference == first + Q(1, 3) * second
    assert difference / overrides == Q(11, 4)


if __name__ == "__main__":
    print("Waiting laws and detours verified:", check_wait_bounds())
    print("Acquisition, failure and signed transmission costs verified:", check_acquisition())
    check_examples()
    check_prefix_difference()
    print("Counterexamples, completion coupling and finite-horizon identity verified.")
