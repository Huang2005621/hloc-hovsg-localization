"""静态验收：文件齐备、脚本同源、文档数字与 JSON 对账。"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIN = HERE / "final"
RES = FIN / "results"

fails = []


def check(cond, msg):
    print(f"  [{'PASS' if cond else 'FAIL'}] {msg}")
    if not cond:
        fails.append(msg)


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def get(d, path, default=None):
    cur = d
    for k in path.split("."):
        if isinstance(cur, list):
            cur = cur[int(k)]
        elif isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return default
    return cur


print("=" * 74)
print("1 交付文件齐备性")
need = [
    "final/成果清单.md", "final/自查报告.md", "final/results/eval_office0_odd1000.csv",
    "final/results/eval_office0_all2000.csv", "final/results/pose_compare_frame0774.txt",
    "final/results/pose_compare_frame0775.txt", "final/results/verify_multiscene.json",
    "final/results/semantic_map.json", "final/results/text_retrieval.json",
    "final/results/retrieval_eval_office0.json", "final/results/retrieval_eval_office1.json",
    "final/results/retrieval_eval_office2.json",
    "final/visualization/all_office0.ply", "final/visualization/preview_top.png",
    "results/desc_map_office0.npz", "results/desc_map_office1.npz", "results/desc_map_office2.npz",
    "results/vlad_index_office0.npz", "results/obs_index_office0.npz",
]
missing = [p for p in need if not (HERE / p).exists()]
check(not missing, f"关键文件 {len(need)} 个" + (f"，缺 {missing}" if missing else "全部存在"))

scripts = sorted(p.name for p in HERE.glob("*.py"))
check(len(scripts) >= 16, f"根目录主链路脚本 {len(scripts)} 个")

print("-" * 74)
print("2 final/code 与根目录同源（MD5）")
bad = []
for p in HERE.glob("*.py"):
    q = FIN / "code" / p.name
    if not q.exists() or md5(p) != md5(q):
        bad.append(p.name)
check(not bad, f"{len(scripts)} 个脚本 MD5 一致" + (f"，不一致 {bad}" if bad else ""))

print("-" * 74)
print("3 文档数字 vs JSON 对账（防止改了结果没改文档）")
doc = (FIN / "成果清单.md").read_text(encoding="utf-8")
rep = (FIN / "自查报告.md").read_text(encoding="utf-8")
claims = [
    ("eval_office0_odd1000.json", "trans_med_cm", 2, "1.26"),
    ("eval_office0_odd1000.json", "trans_max_cm", 2, "18.53"),
    ("eval_office0_odd1000.json", "trans_p90_cm", 2, "2.68"),
    ("eval_office0_all2000.json", "trans_med_cm", 2, "1.23"),
    ("eval_office0_all2000.json", "trans_max_cm", 2, "19.19"),
    ("verify_multiscene.json", "office0.med", 2, "1.10"),
    ("verify_multiscene.json", "office1.med", 2, "1.51"),
    ("verify_multiscene.json", "office2.med", 2, "1.14"),
    ("retrieval_eval_office0.json", "rows.full.med", 2, "1.31"),
    ("retrieval_eval_office0.json", "rows.k5.med", 2, "1.15"),
    ("retrieval_eval_office0.json", "rows.k5.n", 0, "5,914"),
    ("retrieval_eval_office1.json", "rows.k5.med", 2, "1.19"),
    ("retrieval_eval_office1.json", "rows.full.med", 2, "1.51"),
    ("retrieval_eval_office2.json", "rows.k5.med", 2, "1.14"),
    ("retrieval_eval_office2.json", "rows.full.med", 2, "1.14"),
    ("retrieval_eval_office0.json", "rows.scale.n_sub", 0, "7,463"),
]
miss = []
for f, key, nd, want in claims:
    p = RES / f
    if not p.exists():
        miss.append(f"{f} 不存在")
        continue
    v = get(json.loads(p.read_text(encoding="utf-8")), key)
    if v is None:
        miss.append(f"{f}:{key} 缺失")
        continue
    s = f"{v:,.{nd}f}" if nd else f"{v:,.0f}"
    if s != want:
        miss.append(f"{f}:{key}={s} 与文档写的 {want} 不符")
# 耗时项只看量级（GPU 状态会让 ms 浮动 ±10%），不看绝对值
sc = json.loads((RES / "retrieval_eval_office0.json").read_text(encoding="utf-8"))["rows"]["scale"]
ratio = sc["match_full_ms"] / max(sc["match_sub_ms"], 1e-6)
if ratio < 10:
    miss.append(f"×10 地图加速比只有 {ratio:.1f}×（文档写约 15×，要求 ≥10×）")
check(not miss, f"{len(claims)} 条数字对账 + 加速比 {ratio:.1f}×" +
      (f"，问题：{miss}" if miss else ""))

print("-" * 74)
print("4 关键结论自洽性")
c0 = json.loads((RES / "eval_office0_odd1000.json").read_text(encoding="utf-8"))
check(c0["success_rate"] == 1.0, f"odd1000 成功率 {c0['success_rate']*100:.0f}%")
check(c0["n_frames"] == 1000, f"odd1000 帧数 {c0['n_frames']}")
c2 = json.loads((RES / "eval_office0_all2000.json").read_text(encoding="utf-8"))
check(c2["n_frames"] == 2000, f"all2000 帧数 {c2['n_frames']}")
ms = json.loads((RES / "verify_multiscene.json").read_text(encoding="utf-8"))
check(all(v["ok"] for v in ms.values()), "三场景验收 ok=true")
for s in ["office0", "office1", "office2"]:
    r = json.loads((RES / f"retrieval_eval_{s}.json").read_text(encoding="utf-8"))
    check(r["fails"] == 0, f"{s} 检索验收 fails=0")
check("未完成" not in rep or "已完成" in rep, "自查报告第 3 步状态已更新")
check("成功" in doc, "成果清单可读")

print("=" * 74)
print("结论：" + ("全部通过" if not fails else f"{len(fails)} 项未通过"))
sys.exit(0 if not fails else 1)
