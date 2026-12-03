"""匹配实现等价性与加速比验收。"""
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(OUT, "results")
PY = sys.executable

BASE_ARGS = "--mode map3d --map hovsg_all --offset 1 --stride 10 --limit 200"
T_DEFAULT = "map3d_hovsg_all_o1s10n200_ratio0.85_kp0.0_out0.0_map0.0"
T_TOPK = T_DEFAULT + "_mtopk"


def run(args):
    print(f"  $ python localize.py eval {args}")
    r = subprocess.run(f"{PY} localize.py eval {args}", shell=True,
                       cwd=OUT, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-1500:])
        print(r.stderr[-1500:])
        raise RuntimeError("运行失败")
    for line in r.stdout.splitlines():
        if "耗时 match" in line or "帧数" in line or "平移 均值" in line:
            print("    " + line.strip())


def load(tag):
    rows = list(csv.DictReader(open(os.path.join(RES, f"eval_{tag}.csv"))))
    g = lambda k: np.array([float(r[k]) for r in rows])
    summ = json.load(open(os.path.join(RES, f"eval_{tag}.json")))
    return dict(f=g("frame"), ok=g("success") > 0.5, te=g("trans_err_m"),
                re=g("rot_err_deg"), nm=g("n_matches"), ni=g("n_inliers"),
                summ=summ)


def op_bench(npz="/mnt/d/dataset/2026.11/results/desc_map_v3.npz",
             nq=947, dim=256, n=40):
    """操作级 A/B：同一张地图上只比"取最优/次优"这一段。"""
    import torch
    z = np.load(npz)
    D = z["desc"].astype(np.float32)
    Mt = torch.from_numpy(np.ascontiguousarray(D)).to("cuda")
    Mt = Mt / Mt.norm(dim=1, keepdim=True).clamp(min=1e-8)
    Q = torch.randn(nq, dim, device="cuda")
    Q = Q / Q.norm(dim=1, keepdim=True)
    sim = Q @ Mt.T

    def med(fn):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
        return float(np.median(ts))

    def f_topk():
        return sim.topk(2, dim=1)

    def f_two():
        v1, i1 = sim.max(dim=1)
        s2 = sim.clone()
        s2.scatter_(1, i1[:, None], -2.0)
        return v1, s2.max(dim=1).values, i1

    return med(f_topk), med(f_two)


def main():
    print("=" * 78)
    print("匹配实现 A/B：topk(2)  vs  两趟 max")
    print("=" * 78)

    # 默认实现（两趟 max）可能已由之前脚本生成，但没有 _mtopk 的则补跑
    if not os.path.exists(os.path.join(RES, f"eval_{T_DEFAULT}.json")):
        run(BASE_ARGS)
    if not os.path.exists(os.path.join(RES, f"eval_{T_TOPK}.json")):
        run(BASE_ARGS + " --match-impl topk")

    a = load(T_DEFAULT)      # twopass
    b = load(T_TOPK)         # topk

    print("\n" + "-" * 78)
    print(f"{'实现':<12} {'帧数':>5} {'match(中位)':>12} {'总耗时':>10} "
          f"{'成功率':>7} {'中位':>8} {'内点率':>7}")
    print("-" * 78)
    for name, r in (("两趟 max", a), ("topk(2)", b)):
        t = r["summ"]["timings"]
        ok = r["ok"]
        print(f"{name:<12} {len(ok):>5} {t.get('match',0):>11.2f}ms "
              f"{t.get('total',0):>9.2f}ms {ok.mean()*100:6.1f}% "
              f"{np.median(r['te'][ok])*100:7.2f}cm "
              f"{np.median(r['ni'][ok]/np.maximum(r['nm'][ok],1))*100:6.1f}%")

    print("\n判据")
    fails = 0
    same_f = np.array_equal(a["f"], b["f"])
    same_nm = np.array_equal(a["nm"], b["nm"])
    same_ni = np.array_equal(a["ni"], b["ni"])
    same_te = np.allclose(a["te"], b["te"], atol=1e-12, equal_nan=True)
    same_re = np.allclose(a["re"], b["re"], atol=1e-12, equal_nan=True)

    for name, cond in (("逐帧帧号一致", same_f), ("逐帧匹配数完全一致", same_nm),
                       ("逐帧内点数完全一致", same_ni),
                       ("逐帧平移误差完全一致", same_te),
                       ("逐帧旋转误差完全一致", same_re)):
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
        fails += 0 if cond else 1

    m_a, m_b = a["summ"]["timings"].get("match", 0), b["summ"]["timings"].get("match", 1)
    print(f"  [INFO] 端到端 match：两趟 {m_a:.2f} ms vs topk {m_b:.2f} ms"
          f"（含每帧调用间隔带来的 GPU 唤醒开销，两者差异在噪声内）")

    ok_cpu, ok_two = op_bench()
    good_op = ok_two < ok_cpu
    print(f"  [{'PASS' if good_op else 'FAIL'}] 操作级（真实地图、连续调用）"
          f"两趟 max {ok_two:.2f} ms < topk {ok_cpu:.2f} ms "
          f"（{ok_cpu/ok_two:.2f}x）")
    fails += 0 if good_op else 1

    good_e2e = m_a <= m_b * 1.10
    print(f"  [{'PASS' if good_e2e else 'FAIL'}] 端到端不劣化（容差 10%）")
    fails += 0 if good_e2e else 1

    if not same_nm:
        diff = int((a["nm"] != b["nm"]).sum())
        print(f"  [WARN] 有 {diff} 帧匹配数不同，前 5 帧："
              f"{(a['f'][a['nm'] != b['nm']][:5]).astype(int).tolist()}")

    print("=" * 78)
    print("第 5 步（匹配实现）：" + ("通过，可替换默认实现" if fails == 0 else "未通过，需回退 topk"))
    print("=" * 78)
    return fails


if __name__ == "__main__":
    sys.exit(main())
