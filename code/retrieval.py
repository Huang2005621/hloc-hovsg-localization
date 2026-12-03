"""VLAD 全局描述子：编码、检索、可见点投影。"""
import numpy as np
import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class VladIndex:
    def __init__(self, path):
        z = np.load(path)
        self.frame_ids = z["frame_ids"].astype(np.int32)
        self.centroids = z["centroids"].astype(np.float32)
        self.pca_mean = z["pca_mean"].astype(np.float32)
        self.pca_comp = z["pca_comp"].astype(np.float32)
        self.pca_scale = z["pca_scale"].astype(np.float32)
        self.vlad = z["vlad"].astype(np.float32)
        self.k, self.dim = self.centroids.shape
        self._C = torch.from_numpy(self.centroids).to(DEV)
        self._mean = torch.from_numpy(self.pca_mean).to(DEV)
        self._comp = torch.from_numpy(self.pca_comp).to(DEV)
        self._scale = torch.from_numpy(self.pca_scale).to(DEV)
        self._V = torch.from_numpy(self.vlad).to(DEV)
        self._pos = {int(f): i for i, f in enumerate(self.frame_ids)}

    def encode(self, desc):
        """desc: (n,256) 单帧描述子 -> (D,) L2 归一化全局描述子。"""
        d = np.asarray(desc, dtype=np.float32)
        if len(d) == 0:
            return np.zeros(self.pca_comp.shape[0], np.float32)
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-8)
        with torch.no_grad():
            dt = torch.from_numpy(d).to(DEV)
            assign = (dt @ self._C.T).argmax(1)
            V = torch.zeros(self.k, dt.shape[1], device=DEV)
            V.index_add_(0, assign, dt - self._C[assign])
            V = V / V.norm(dim=1, keepdim=True).clamp(min=1e-8)
            v = V.reshape(-1) - self._mean
            v = (v @ self._comp.T) * self._scale
            v = v / v.norm().clamp(min=1e-8)
        return v.cpu().numpy().astype(np.float32)

    def search(self, desc, k=10, exclude=None):
        """返回 (帧号数组, 相似度数组)，按相似度降序。desc 可为 (n,256) 或已编码向量。"""
        q = desc if (isinstance(desc, np.ndarray) and desc.ndim == 1) else self.encode(desc)
        with torch.no_grad():
            s = (self._V @ torch.from_numpy(q).to(DEV)).cpu().numpy()
        if exclude is not None:
            # exclude 传的是帧号，映射成库内下标；不在库里的帧直接忽略
            pos = [self._pos[int(f)] for f in np.atleast_1d(exclude) if int(f) in self._pos]
            if pos:
                s[np.asarray(pos, dtype=int)] = -np.inf
        idx = np.argsort(-s)[:k]
        return self.frame_ids[idx], s[idx]


def visible_points(T_c2w, depth, K, pts, tol=0.05, zmin=0.1):
    """返回该帧可见的地图点下标（z 范围 + 深度一致性）。"""
    R = np.asarray(T_c2w)[:3, :3]
    t = np.asarray(T_c2w)[:3, 3]
    cam = (pts - t) @ R                     # world -> camera（行向量右乘 R）
    z = cam[:, 2]
    uvw = cam @ np.asarray(K).T
    zz = np.maximum(z, 1e-6)
    u = np.round(uvw[:, 0] / zz).astype(np.int32)
    v = np.round(uvw[:, 1] / zz).astype(np.int32)
    h, w = depth.shape
    ok = (z > zmin) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    idx = np.where(ok)[0]
    d = depth[v[idx], u[idx]].astype(np.float32)
    keep = np.abs(z[idx] - d) < tol
    return idx[keep]


def load_depth(path, scale=6553.5):
    import cv2
    d = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if d is None:
        raise FileNotFoundError(path)
    return d.astype(np.float32) / scale
