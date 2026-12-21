"""复核 benchmark.py 的四次配对回放 JSONL。只读原始数据，另存 JSON 和 CSV。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from nanobench.generator import generate_requests


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(meta, case, group):
    """按原始时间戳重算指标。一次失败会中止整个汇总，避免漏报失败样本。"""
    runs = group["runs"]
    order = group["order"]
    check(group["kind"] == "group" and "error" not in group, str(group.get("error")))
    check(sorted(order) == ["T1", "T2", "T3", "T4"] and order == list(runs), "四次回放不完整")
    check(group["warmup"] == (group["rep"] < 0) and group["seed"] == meta["seed"] + group["rep"], "种子或热身标记错误")
    requests = generate_requests(4, 544, case["prefix"], case["groups"], group["seed"],
                                 "round_robin" if case["groups"] == 2 else "grouped")
    digest = hashlib.sha256(json.dumps([r.token_ids for r in requests]).encode()).hexdigest()
    check(group["input_hash"] == digest and group["request_ids"] == [r.request_id for r in requests],
          "无法按种子复现输入或提交顺序")
    n = meta["output_tokens"]
    for key, run in runs.items():
        check(run["counts"] == {str(i): n for i in range(4)} and run["output_tokens"] == 4*n, "输出长度不一致")
        check(np.isfinite(run["total_ms"]) and run["total_ms"] > 0, "整批时间异常")
        if key in ("T1", "T3"):
            continue
        a, b, c = run["arrival_s"], run["submitted_s"], run["end_s"]
        ts = np.array([run["token_times_s"][str(i)] for i in range(4)])
        check(ts.shape == (4, n) and a <= b <= ts.min() and ts.max() <= c and
              np.all(np.diff(ts, axis=1) > 0), "时间戳异常")
        np.testing.assert_allclose((c-a)*1000, run["total_ms"])
        check(sorted(m["request_id"] for m in run["metrics"]) == list(range(4)), "指标缺少请求")
        for m in run["metrics"]:
            t = ts[m["request_id"]]
            check(m["output_tokens"] == n, "请求输出数不符")
            np.testing.assert_allclose([m["ttft_ms"], m["e2e_ms"]], (t[[0, -1]]-a)*1000)
            np.testing.assert_allclose(m["itl_ms"], np.diff(t)*1000)
            if n > 1:
                np.testing.assert_allclose(m["tpot_ms"], np.mean(np.diff(t))*1000)
            else:
                check(m["tpot_ms"] is None, "单 token 不应有 TPOT")
    a, b, c, d = (runs[k]["total_ms"] for k in ("T1", "T2", "T3", "T4"))
    ttft = [np.mean([m["ttft_ms"] for m in runs[k]["metrics"]]) for k in ("T2", "T4")]
    for key, expected in dict(saved_ms=a-c, recorded_saved_ms=b-d, old_overhead_ms=b-a,
                              new_overhead_ms=d-c, bias_ms=(b-a)-(d-c),
                              ttft_saved_ms=ttft[0]-ttft[1]).items():
        np.testing.assert_allclose(group[key], expected, atol=1e-8)


def summarize(groups, draws):
    """固定配对。每次抽出 n 个完整实验组，四种配置及其全部请求一起移动。"""
    n = len(groups)
    indices = np.random.default_rng(42).integers(n, size=(draws, n))
    old_first = np.array([g["order"].index("T1") < g["order"].index("T3") for g in groups])
    for left, right in (("T1", "T3"), ("T2", "T4"), ("T1", "T2")):
        first = sum(g["order"].index(left) < g["order"].index(right) for g in groups)
        check(abs(first*2-n) <= 1, "顺序未平衡")
    check(all(("T2" in g["order"][:2]) == ("T4" in g["order"][:2]) and
              (g["order"].index("T2") < g["order"].index("T4")) == old_first[i]
              for i, g in enumerate(groups)), "记录顺序和预期不符")

    def stats(x):
        lo, hi = np.quantile(x[indices].mean(axis=1), [0.025, 0.975])
        return dict(mean=float(x.mean()), ci95=[float(lo), float(hi)], median=float(np.median(x)),
                    positive=int((x > 0).sum()), min=float(x.min()), max=float(x.max()),
                    old_first=float(x[old_first].mean()) if old_first.any() else None,
                    new_first=float(x[~old_first].mean()) if (~old_first).any() else None)

    def pair(a, b):
        # 描述性分位数用全部观测。均值的配对区间按组计算。
        delta = a.reshape(n, -1).mean(axis=1) - b.reshape(n, -1).mean(axis=1)
        return dict(old=float(a.mean()), new=float(b.mean()), saved=stats(delta),
                    reduction_pct=float(100*(1-b.mean()/a.mean())),
                    p50=[float(np.median(x)) for x in (a, b)],
                    p95=[float(np.quantile(x, .95, method="inverted_cdf")) for x in (a, b)])

    a, b, c, d = (np.array([g["runs"][k]["total_ms"] for g in groups]) for k in ("T1","T2","T3","T4"))
    outputs = groups[0]["runs"]["T1"]["output_tokens"]
    gain = 100*(a[indices].mean(axis=1)/c[indices].mean(axis=1)-1)
    result = dict(groups=n, total_ms=pair(a, c), recorded_ms=pair(b, d),
                  old_overhead_ms=stats(b-a), new_overhead_ms=stats(d-c), bias_ms=stats((b-a)-(d-c)),
                  output_tps=[float(1000*outputs/x.mean()) for x in (a, c)],
                  requests_s=[float(4000/x.mean()) for x in (a, c)],
                  output_gain_pct=float(100*(a.mean()/c.mean()-1)),
                  output_gain_ci95_pct=np.quantile(gain, [.025, .975]).tolist())
    times = []
    for key in ("T2", "T4"):
        runs = [group["runs"][key] for group in groups]
        times.append(np.array([[np.subtract(run["token_times_s"][str(i)], run["arrival_s"])*1000
                                for i in range(4)] for run in runs]))
    metrics = {"ttft_ms": lambda t: t[:, :, 0], "e2e_ms": lambda t: t[:, :, -1]}
    if times[0].shape[-1] > 1:
        metrics.update(second_ms=lambda t: t[:, :, 1], first_itl_ms=lambda t: t[:, :, 1]-t[:, :, 0],
                       tpot_ms=lambda t: np.diff(t, axis=2).mean(axis=2),
                       max_itl_ms=lambda t: np.diff(t, axis=2).max(axis=2),
                       itl_ms=lambda t: np.diff(t, axis=2))
    result["requests"] = {}
    for name, extract in metrics.items():
        old, new = (extract(t) for t in times)
        result[name] = pair(old, new)
        for i, rid in enumerate("ABCD"):
            result["requests"].setdefault(rid, {})[name] = pair(old[:, i], new[:, i])
    return result


def analyze(path, draws=20000):
    with path.open(encoding="utf-8") as f:
        meta = json.loads(next(f))
        check(meta["kind"] == "meta" and meta["modes"] == {"T1":[0,False], "T2":[0,True],
                                                          "T3":[1,False], "T4":[1,True]}, "模式不匹配")
        cases = {c["name"]: c for c in meta["cases"]}
        rows = {name: {} for name in cases}
        for line_no, line in enumerate(f, 2):
            g = json.loads(line)
            name, rep = g["case"], g["rep"]
            check(name in cases and rep not in rows[name], f"第 {line_no} 行重复或未知")
            try:
                verify(meta, cases[name], g)
            except Exception as exc:
                raise ValueError(f"第 {line_no} 行 {name} 第 {rep} 组异常，{exc}") from exc
            rows[name][rep] = g
    output = dict(meta=meta, bootstrap=dict(draws=draws, seed=42, unit="group"), results={})
    for name, case in rows.items():
        check(sorted(case) == list(range(-meta["warmup"], meta["groups"])), f"{name} 组数不全")
        output["results"][name] = summarize([case[i] for i in range(meta["groups"])], draws)
    return output


def save(path, output):
    path.with_suffix(".json").write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    with path.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["场景","范围","指标","旧版均值","新版均值","节省量或开销均值","95%下限","95%上限",
                    "配对中位数","正值组数","总组数","旧版先跑时均差","新版先跑时均差","旧版P95","新版P95"])
        for case, data in output["results"].items():
            for scope, values in [("全部", data), *data["requests"].items()]:
                for key, m in values.items():
                    if not key.endswith("_ms"):
                        continue
                    s = m.get("saved", m)
                    w.writerow([case, scope, key, m.get("old"), m.get("new"), s["mean"], *s["ci95"],
                                s["median"], s["positive"], data["groups"], s["old_first"], s["new_first"],
                                *m.get("p95", [None, None])])
            print(f"{case:12} TTFT节省 {data['ttft_ms']['saved']['mean']:+.3f} ms  "
                  f"整批节省 {data['total_ms']['saved']['mean']:+.3f} ms  吞吐 {data['output_gain_pct']:+.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--draws", type=int, default=20000)
    args = parser.parse_args()
    save(args.input.with_name(args.input.stem + "_report"), analyze(args.input, args.draws))
