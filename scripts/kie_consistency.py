"""多次读取的结果 → 每个字符的稳定度 → KIE-HVQA 格式的答案。纯 Python，不用 GPU。

做法：
  1. 每条样本有若干次读取。先挑"中心读取"当骨架：到其它读取的平均编辑距离最小的那一次。
  2. 把每次读取都对齐回骨架。骨架某个位置上，对齐到同一个字符的读取占比，就是这个字符的稳定度。
  3. 按稳定度分三档，规则与基准对三类字符的定义一致：
       稳定度 >= TAU_CLEAR                清晰      进 clear 列表，进 Final
       至少 2 次读取一致，但没到 TAU_CLEAR   不够清晰   进 not clear enough 列表，进 Final
       只有骨架自己这么读                  认不出     两个列表都不进，Final 里用空格占位
骨架里的空格原样保留。模型用空格表示读不出的字符，原文的词间空格也是空格，两者分不开，空格不进列表。

读取子集：all = 全部读取；sample = 只看原分辨率下的读取（1 次贪心 + 5 次采样）；scale = 只看贪心解码、不同缩放。
默认口径：all + 多数一致算清晰（文件名里的 c05），这是看结果之前定好的；其余组合只作敏感性分析。

用法: python kie_consistency.py <多次读取jsonl> <输出目录> <标记>     每个组合出一个 <标记>_<子集>_c<阈值>.jsonl
      python kie_consistency.py --selftest
"""
import collections
import json
import math
import os
import sys

READ_SETS = {"all": lambda d: True,
             "sample": lambda d: d["scale"] == 1.0,
             "scale": lambda d: d["kind"] == "greedy"}
TAUS = {"all": (("10", 1.0), ("085", 0.85), ("065", 0.65), ("05", 0.5), ("035", 0.35)),
        "sample": (("10", 1.0), ("05", 0.5)), "scale": (("10", 1.0), ("05", 0.5))}
DEFAULT = ("all", "05")  # 先定好的默认口径
LEVELS = ("全一致", "过半", "少数", "仅骨架")
MAX_READ_LEN = 200


def clean(t):
    t = " ".join(t.strip().strip("`").strip().split())
    return t if len(t) <= MAX_READ_LEN else ""  # 太长的多半是在解释而不是在读，当作没读出来


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def matches(b, r):
    """骨架 b 的每个位置上，读取 r 是否对齐到了同一个字符。对齐方式是编辑距离回溯：
    替换（代价 1）优先于"删一个再插一个"（代价 2），所以骨架的字符要么对上同一个字符，要么算没对上。"""
    n, m = len(b), len(r)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        bi = b[i - 1]
        for j in range(1, m + 1):
            dp[i][j] = min(dp[i - 1][j - 1] + (bi != r[j - 1]), dp[i - 1][j] + 1, dp[i][j - 1] + 1)
    ok = [False] * n
    i, j = n, m
    while i or j:
        if i and j and dp[i][j] == dp[i - 1][j - 1] + (b[i - 1] != r[j - 1]):
            ok[i - 1] = b[i - 1] == r[j - 1]
            i, j = i - 1, j - 1
        elif i and dp[i][j] == dp[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return ok


def backbone(reads):
    """中心读取：到其它读取的平均归一化编辑距离最小。并列时取最靠前的一次（原分辨率的贪心解码排在最前）。"""
    def cost(k):
        return sum(lev(reads[k], r) / max(len(reads[k]), len(r), 1) for r in reads)
    return min(range(len(reads)), key=lambda k: (cost(k), k))


def build(reads, tau_clear):
    """reads 是清洗后的字符串列表。返回 (答案字典, 骨架里每个非空格字符的稳定度)。"""
    k = len(reads)
    b = reads[backbone(reads)]
    votes = [0] * len(b)
    for r in reads:
        for j, ok in enumerate(matches(b, r)):
            votes[j] += ok
    need = math.ceil(tau_clear * k - 1e-9)
    clear, nc, final = [], [], []
    for j, c in enumerate(b):
        if c == " ":
            final.append(c)
        elif votes[j] >= need:
            clear.append(c)
            final.append(c)
        elif votes[j] >= 2:
            nc.append(c)
            final.append(c)
        else:
            final.append(" ")
    ans = {"clear Char-level OCR": " ".join(clear), "not clear enough Char-level OCR": " ".join(nc),
           "clear number": len(clear), "not clear enough number": len(nc), "Final OCR": "".join(final)}
    return ans, [votes[j] / k for j, c in enumerate(b) if c != " "]


def main():
    src, out_dir, tag = sys.argv[1], sys.argv[2], sys.argv[3]
    rows = [json.loads(l) for l in open(src, encoding="utf-8")]
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(s, name, tau) for s, specs in TAUS.items() for name, tau in specs]
    outs = {job: open(os.path.join(out_dir, f"{tag}_{job[0]}_c{job[1]}.jsonl"), "w", encoding="utf-8")
            for job in jobs}
    hist = collections.defaultdict(collections.Counter)  # 各子集里骨架字符的得票档位，看模型整体有多不稳
    for r in rows:
        reads_all = [dict(d, text=clean(d["text"])) for d in r["reads"]]
        for name, keep in READ_SETS.items():
            reads = [d["text"] for d in reads_all if keep(d)]
            for cname, tau in TAUS[name]:
                ans, st = build(reads, tau)
                outs[(name, cname, tau)].write(json.dumps({
                    "index": r["index"], "id": r["id"], "image": r["image"], "mode": "official",
                    "answer": r["answer"], "response": json.dumps(ans, ensure_ascii=False)},
                    ensure_ascii=False) + "\n")
            for v in st:
                c = round(v * len(reads))
                hist[name][LEVELS[0] if c == len(reads) else LEVELS[1] if c >= len(reads) / 2
                           else LEVELS[2] if c >= 2 else LEVELS[3]] += 1
    for f in outs.values():
        f.close()
    for name in READ_SETS:
        tot = sum(hist[name].values())
        print(f"{name}: 骨架字符 {tot} 个 | " + " | ".join(
            f"{lv} {hist[name][lv]}（{hist[name][lv] / tot:.0%}）" for lv in LEVELS))
    for (s, cname, _), f in outs.items():
        n = sum(1 for _ in open(f.name, encoding="utf-8"))
        print(f"{'[默认口径] ' if (s, cname) == DEFAULT else ''}{os.path.basename(f.name)}  {n} 行")
    print(f"KIE_CONSISTENCY_DONE {len(rows)} 条 -> {out_dir}/{tag}_*.jsonl")


def selftest():
    cases = [("abc", "axc", [1, 0, 1]), ("abc", "ab", [1, 1, 0]), ("abc", "xabc", [1, 1, 1]),
             ("a", "", [0]), ("", "a", []), ("ab", "ba", [0, 0]), ("19 lbs", "19  lbs", [1, 1, 1, 1, 1, 1])]
    for b, r, e in cases:
        got = [int(x) for x in matches(b, r)]
        assert got == e, (b, r, got)
    reads = ["2036-12-20", "2036-11-20", "2036-12-20", "2036-12-20", "2036-12-28"]
    ans, _ = build(reads, 0.85)  # 4/5 一致，没到 85%
    assert ans["clear Char-level OCR"] == "2 0 3 6 - 1 - 2" and ans["not clear enough Char-level OCR"] == "2 0", ans
    assert ans["Final OCR"] == "2036-12-20" and ans["clear number"] == 8, ans
    ans, _ = build(reads, 0.5)  # 4/5 过半，都算清晰
    assert ans["clear Char-level OCR"] == "2 0 3 6 - 1 2 - 2 0" and ans["not clear enough Char-level OCR"] == "", ans
    ans, _ = build(["195 lbs", "19  lbs", "195 lbs", "19  lbs", "193 lbs"], 0.5)  # 5 只有 2/5 的读取认出来
    assert ans["clear Char-level OCR"] == "1 9 l b s" and ans["not clear enough Char-level OCR"] == "5", ans
    assert ans["Final OCR"] == "195 lbs", ans
    ans, _ = build(["A7B", "A1B", "A2B", "A3B"], 0.5)  # 中间那个字只有骨架自己这么读，认不出
    assert ans["clear Char-level OCR"] == "A B" and ans["Final OCR"] == "A B", ans
    assert build([""] * 9, 0.5)[0]["Final OCR"] == ""
    print("kie_consistency 自测通过")


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["--selftest"] else main()
