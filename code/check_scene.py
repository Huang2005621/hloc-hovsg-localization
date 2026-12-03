"""检查场景数据完整性：帧数、深度、轨迹、网格。"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/mnt/d/replica数据集/Replica")
SCENES = ["office0", "office1", "office2", "room0"]


def load_K(cam_json):
    c = json.load(open(cam_json))["camera"]
    K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1.0]])
    return K, c["scale"], c["w"], c["h"]


def main():
    cam = ROOT / "cam_params.json"
    if not cam.exists():
        print(f"[FAIL] 缺 {cam}")
        return 1
    K, scale, w, h = load_K(cam)
    print(f"cam_params: fx={K[0,0]:.1f} cx={K[0,2]:.1f} scale={scale} {w}x{h}")

    fails = 0
    for sc in SCENES:
        d = ROOT / sc
        if not d.exists():
            print(f"\n[{sc}] 不存在，跳过")
            continue
        res = d / "results"
        rgb = sorted(res.glob("frame*.jpg"))
        dep = sorted(res.glob("depth*.png"))
        traj = np.loadtxt(d / "traj.txt").reshape(-1, 4, 4) if (d / "traj.txt").exists() else None
        mesh = ROOT / f"{sc}_mesh.ply"
        print(f"\n[{sc}] rgb={len(rgb)} depth={len(dep)} traj={0 if traj is None else len(traj)} "
              f"mesh={'有' if mesh.exists() else '无'}")

        ok = True
        if not (len(rgb) == len(dep) == (0 if traj is None else len(traj))):
            print("  [FAIL] 帧数与轨迹不一致")
            ok = False
        if traj is not None:
            C = traj[:, :3, 3]
            step = np.linalg.norm(np.diff(C, axis=0), axis=1)
            print(f"  轨迹总长 {step.sum():.2f} m | 单步中位 {np.median(step)*1000:.1f} mm | "
                  f"bbox x[{C[:,0].min():.2f},{C[:,0].max():.2f}] "
                  f"y[{C[:,1].min():.2f},{C[:,1].max():.2f}] "
                  f"z[{C[:,2].min():.2f},{C[:,2].max():.2f}]")
        if rgb and dep:
            im = cv2.imread(str(rgb[len(rgb)//2]))
            dm = cv2.imread(str(dep[len(dep)//2]), cv2.IMREAD_UNCHANGED)
            print(f"  rgb {im.shape} mean {im.mean():.1f} | depth {dm.shape} {dm.dtype} "
                  f"max {dm.max()} (~{dm.max()/scale:.2f} m) 有效 {np.mean(dm>0)*100:.1f}%")
            if dm.shape[:2] != (h, w):
                print(f"  [WARN] 深度尺寸 {dm.shape} 与 cam_params ({h},{w}) 不一致")
                ok = False
        if mesh.exists() and traj is not None:
            import open3d as o3d
            p = np.asarray(o3d.io.read_point_cloud(str(mesh)).points)
            lo, hi = p.min(0), p.max(0)
            clo, chi = traj[:, :3, 3].min(0), traj[:, :3, 3].max(0)
            inside = ((clo > lo - 0.3) & (chi < hi + 0.3)).all()
            print(f"  网格 {len(p)} 点 bbox [{lo.round(2)}]~[{hi.round(2)}] "
                  f"| 轨迹在网格内: {inside}")
            if not inside:
                print("  [WARN] 轨迹超出网格包围盒，坐标系可能不同源")
        print(f"  {'[PASS]' if ok else '[FAIL]'} {sc}")
        fails += 0 if ok else 1

    print("\n" + "=" * 60)
    print("全部场景检查：" + ("通过" if fails == 0 else f"{fails} 个场景有问题"))
    return fails


if __name__ == "__main__":
    sys.exit(main())
