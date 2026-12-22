"""Nhận diện: vector FaceNet 512 chiều -> tên người dùng hoặc người lạ (Luồng 2, mục 3.6.3).

Hai bước, theo thứ tự:
  1. SVM tuyến tính one-vs-rest trả lời "giống ai nhất" (bỏ qua khi chỉ có 1 người đăng ký).
  2. d² tới vector đại diện của CHÍNH người đó trả lời "có đủ giống không":
     d² <= tau -> chấp nhận; ngược lại -> người lạ.
d² là bình phương khoảng cách Euclid giữa hai vector đơn vị, trong [0, 4].

Chưa chọn tau thì mọi người đều bị coi là người lạ (không mở khoá).
CSDL (.npz) chỉ lưu vector từng ảnh, tên, tau, C; SVM và vector đại diện được dựng lại khi nạp,
nên không cần pickle và không phụ thuộc phiên bản scikit-learn. File này là dữ liệu sinh trắc
học: không đưa lên GitHub, chỉ dùng mã p01, p02...

Ví dụ (mỗi thư mục chứa crop mặt đã qua gate):
    python face_recognizer.py users.npz enroll p01 dataset/picam_crops/face/real/p01/<video>
    python face_recognizer.py users.npz calibrate --known p01=<video khác của p01> \
        --strangers <video người lạ 1> <video người lạ 2> --target-far 0.01
    python face_recognizer.py users.npz test --known p01=<video thứ ba> --strangers <người lạ khác>
    python face_recognizer.py users.npz list
    python pipeline.py --camera --users users.npz --pad-model <model PAD>
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import SVC

from face_embedder import EMBEDDING_DIM, IMAGE_EXTS, squared_distance

C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)


@dataclass(frozen=True)
class Identity:
    name: Optional[str]    # None = người lạ, không mở khoá
    candidate: str         # người giống nhất theo SVM (để ghi log)
    distance: float        # d² tới vector đại diện của candidate
    tau: Optional[float]

    @property
    def accepted(self) -> bool:
        return self.name is not None


def _check_vectors(z: np.ndarray) -> np.ndarray:
    z = np.atleast_2d(np.asarray(z, dtype=np.float64))
    if z.ndim != 2 or z.shape[1] != EMBEDDING_DIM or len(z) == 0:
        raise ValueError(f"cần vector (N, {EMBEDDING_DIM}), nhận được {z.shape}")
    if not np.allclose(np.linalg.norm(z, axis=1), 1.0, atol=1e-3):  # NaN cũng bị chặn ở đây
        raise ValueError("vector phải được chuẩn hoá L2 (dùng FaceEmbedder)")
    return z


def _make_svm(c: float) -> OneVsRestClassifier:
    # Không z-score: các chiều đã cùng thang đo sau chuẩn hoá L2.
    return OneVsRestClassifier(SVC(kernel="linear", C=c, class_weight="balanced"))


class FaceRecognizer:
    def __init__(self, c: float = 1.0, tau: Optional[float] = None) -> None:
        self.c, self.tau = float(c), tau
        self._z = np.empty((0, EMBEDDING_DIM))
        self._y = np.empty(0, dtype=str)
        self._fit()

    # ---- Người dùng ------------------------------------------------------
    @property
    def users(self) -> Dict[str, int]:
        """Tên -> số ảnh đăng ký."""
        names, counts = np.unique(self._y, return_counts=True)
        return {str(n): int(k) for n, k in zip(names, counts)}

    def enroll(self, name: str, embeddings: np.ndarray) -> None:
        """Thêm vector của một người (đã có thì bổ sung), rồi huấn luyện lại SVM."""
        if not name or name != name.strip():
            raise ValueError("tên người dùng không hợp lệ")
        z = _check_vectors(embeddings)
        self._z = np.concatenate([self._z, z])
        self._y = np.concatenate([self._y, np.full(len(z), name)])
        self._fit()

    def remove(self, name: str) -> None:
        if name not in self.users:
            raise KeyError(name)
        keep = self._y != name
        self._z, self._y = self._z[keep], self._y[keep]
        self._fit()

    def _fit(self) -> None:
        self._names = np.unique(self._y)
        means = [self._z[self._y == n].mean(axis=0) for n in self._names]
        self._centroids = np.array([m / np.linalg.norm(m) for m in means])
        self._svm = _make_svm(self.c).fit(self._z, self._y) if len(self._names) >= 2 else None

    # ---- Nhận diện -------------------------------------------------------
    def candidates(self, embeddings: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(người giống nhất theo SVM, d² tới vector đại diện của người đó), chưa xét tau."""
        if not len(self._names):
            raise ValueError("chưa có người dùng nào đăng ký")
        z = _check_vectors(embeddings)
        names = np.full(len(z), self._names[0]) if self._svm is None else self._svm.predict(z)
        centroids = self._centroids[np.searchsorted(self._names, names)]
        d2 = np.clip(2.0 - 2.0 * np.sum(z * centroids, axis=1), 0.0, 4.0)
        return names, d2

    def identify(self, embedding: np.ndarray) -> Identity:
        names, d2 = self.candidates(embedding)
        if len(names) != 1:
            raise ValueError("identify() nhận một vector; dùng candidates() cho nhiều vector")
        ok = self.tau is not None and d2[0] <= self.tau
        return Identity(str(names[0]) if ok else None, str(names[0]), float(d2[0]), self.tau)

    # ---- Chọn tham số ----------------------------------------------------
    def tune_c(self, grid: Sequence[float] = C_GRID, n_splits: int = 5) -> Dict[float, float]:
        """Chọn C bằng kiểm định chéo trên ảnh đăng ký; hoà thì lấy C gần 1 nhất. Trả về độ chính xác."""
        n_splits = min(n_splits, min(self.users.values(), default=0))
        if self._svm is None or n_splits < 2:
            return {}
        folds = list(StratifiedKFold(n_splits, shuffle=True, random_state=0).split(self._z, self._y))
        acc = {
            float(c): float(np.mean([
                np.mean(_make_svm(c).fit(self._z[a], self._y[a]).predict(self._z[b]) == self._y[b])
                for a, b in folds]))
            for c in grid
        }
        self.c = min(acc, key=lambda c: (-acc[c], abs(np.log10(c))))
        self._fit()
        return acc

    def calibrate(self, strangers: np.ndarray, target_far: float = 0.01) -> float:
        """Đặt tau lớn nhất mà tỉ lệ người lạ được chấp nhận trên tập kiểm định <= target_far.

        Người lạ ở đây phải khác người đã đăng ký và khác người lạ dùng để báo cáo kết quả.
        """
        if not 0.0 <= target_far < 1.0:
            raise ValueError("target_far phải trong [0, 1)")
        d2 = np.sort(self.candidates(strangers)[1])
        allowed = int(np.floor(target_far * len(d2) + 1e-9))  # số mẫu người lạ được phép lọt
        # Ngay dưới mẫu người lạ đầu tiên phải chặn. Nếu mẫu đó có d² = 0 thì tau < 0: từ chối tất cả.
        self.tau = float(np.nextafter(d2[allowed], -np.inf))
        return self.tau

    def evaluate(self, known: Optional[np.ndarray], known_names: Sequence[str],
                 strangers: Optional[np.ndarray]) -> Dict[str, float]:
        """FAR (người lạ được nhận), FRR (người dùng bị từ chối), MIR (nhận nhầm người dùng khác)."""
        if self.tau is None:
            raise ValueError("chưa chọn tau")
        out = {"FAR": float("nan"), "FRR": float("nan"), "MIR": float("nan"), "n_known": 0, "n_strangers": 0}
        if strangers is not None and len(strangers):
            d2 = self.candidates(strangers)[1]
            out.update(FAR=float(np.mean(d2 <= self.tau)), n_strangers=len(d2))
        if known is not None and len(known):
            truth = np.asarray(known_names)
            unknown = set(truth.tolist()) - set(self.users)
            if len(truth) != len(known) or unknown:
                raise ValueError(f"nhãn không khớp số mẫu hoặc chưa đăng ký: {sorted(unknown)}")
            names, d2 = self.candidates(known)
            ok = d2 <= self.tau
            out.update(FRR=float(np.mean(~ok)), MIR=float(np.mean(ok & (names != truth))), n_known=len(d2))
        return out

    # ---- Lưu / nạp -------------------------------------------------------
    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("wb") as f:
            np.savez(f, z=self._z.astype(np.float32), y=self._y.astype(str), c=self.c,
                     tau=np.nan if self.tau is None else self.tau)
        os.replace(tmp, path)  # mất điện giữa chừng không làm hỏng CSDL cũ

    @classmethod
    def load(cls, path: Path) -> "FaceRecognizer":
        with np.load(path, allow_pickle=False) as f:
            tau = float(f["tau"])
            rec = cls(c=float(f["c"]), tau=None if np.isnan(tau) else tau)
            z, y = f["z"], f["y"]
        if len(z):
            if len(z) != len(y):
                raise ValueError(f"CSDL hỏng: {path}")
            rec._z, rec._y = _check_vectors(z), y
            rec._fit()
        return rec


# ----------------------------------------------------------------------------
# Dòng lệnh
# ----------------------------------------------------------------------------
def _embed_folder(embedder, folder: Path, max_images: int) -> np.ndarray:
    from face_detector import read_image_rgb

    if not folder.is_dir():
        raise SystemExit(f"Không có thư mục {folder}")
    paths = sorted(f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTS)
    if not paths:
        raise SystemExit(f"Không có ảnh trong {folder}")
    picked = np.unique(np.linspace(0, len(paths) - 1, max_images).astype(int))
    return embedder.embed_batch([read_image_rgb(paths[i]) for i in picked])


def _load_known(embedder, specs: List[str], max_images: int):
    zs, ys = [], []
    for spec in specs:
        name, sep, folder = spec.partition("=")
        if not sep:
            raise SystemExit(f"--known cần dạng tên=thư_mục, nhận được {spec!r}")
        z = _embed_folder(embedder, Path(folder), max_images)
        zs.append(z)
        ys += [name] * len(z)
    return (np.concatenate(zs), ys) if zs else (None, [])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("db", type=Path, help="file CSDL người dùng (.npz)")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("enroll", help="đăng ký một người từ các thư mục crop")
    s.add_argument("name")
    s.add_argument("folders", type=Path, nargs="+")
    s.add_argument("--max-images", type=int, default=20, help="số ảnh tối đa mỗi thư mục")
    s = sub.add_parser("remove", help="xoá một người")
    s.add_argument("name")
    sub.add_parser("list", help="xem người dùng, tau, C")
    for cmd, text in (("calibrate", "chọn C và tau trên tập kiểm định"), ("test", "đo FAR/FRR/MIR, không đổi tham số")):
        s = sub.add_parser(cmd, help=text)
        s.add_argument("--known", nargs="+", default=[], metavar="TEN=THU_MUC")
        s.add_argument("--strangers", type=Path, nargs="+", required=cmd == "calibrate", default=[])
        s.add_argument("--max-images", type=int, default=20)
        if cmd == "calibrate":
            s.add_argument("--target-far", type=float, default=0.01)
    args = p.parse_args()

    if args.cmd != "enroll" and not args.db.is_file():
        raise SystemExit(f"Chưa có {args.db}, hãy enroll trước")
    rec = FaceRecognizer.load(args.db) if args.db.is_file() else FaceRecognizer()

    if args.cmd == "remove":
        if args.name not in rec.users:
            raise SystemExit(f"Không có người dùng {args.name!r}")
        rec.remove(args.name)
        rec.save(args.db)
    elif args.cmd != "list":
        if args.max_images < 1:
            p.error("--max-images phải >= 1")
        from face_embedder import FaceEmbedder

        embedder = FaceEmbedder()
        if args.cmd == "enroll":
            for folder in args.folders:
                rec.enroll(args.name, _embed_folder(embedder, folder, args.max_images))
            rec.save(args.db)
        else:
            known, names = _load_known(embedder, args.known, args.max_images)
            strangers = (np.concatenate([_embed_folder(embedder, f, args.max_images) for f in args.strangers])
                         if args.strangers else None)
            if args.cmd == "calibrate":
                rec.tune_c()
                rec.calibrate(strangers, args.target_far)
            m = rec.evaluate(known, names, strangers)
            if args.cmd == "calibrate":
                rec.save(args.db)
            print(f"FAR {m['FAR']:.4f} ({m['n_strangers']} mẫu người lạ) | "
                  f"FRR {m['FRR']:.4f}, MIR {m['MIR']:.4f} ({m['n_known']} mẫu người dùng)")

    tau = "chưa chọn (từ chối tất cả)" if rec.tau is None else f"{rec.tau:.4f}"
    print(f"Người dùng (số ảnh): {rec.users or 'chưa có'} | tau = {tau} | C = {rec.c:g}")


if __name__ == "__main__":
    main()
