"""FaceNet: crop mặt -> vector nhúng 512 chiều, chuẩn hoá L2 (khối nhận diện của Luồng 2).

Vị trí trong pipeline: PAD kết luận 'real' -> embed_decision() lấy crop nét nhất
(Decision.best_face) -> vector 512 chiều -> SVM nhận diện + ngưỡng người lạ (chưa viết).
Đăng ký người dùng (Luồng 3) dùng cùng lớp này qua embed_batch() để tiền xử lý giống nhau.

Mạng: InceptionResnetV1 của facenet-pytorch, trọng số 'vggface2', không huấn luyện lại.
Lần chạy đầu cần mạng để tải trọng số (~107 MB), sau đó đọc từ cache của torch.

Ví dụ:
    from face_embedder import FaceEmbedder
    embedder = FaceEmbedder()                  # nạp mạng một lần khi khởi động
    z = embedder.embed_decision(decision)      # (512,) float32, |z| = 1

    # Kiểm tra: mỗi thư mục là crop mặt của MỘT người, in khoảng cách cùng/khác người
    python face_embedder.py --people thu_muc_A thu_muc_B
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import cv2
import numpy as np

from face_detector import FACENET_SIZE, DetectedFace, read_image_rgb

if TYPE_CHECKING:
    from pipeline import Decision

EMBEDDING_DIM = 512
PRETRAINED = "vggface2"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def preprocess(crop_rgb: np.ndarray) -> np.ndarray:
    """Crop RGB uint8 (H, W, 3) -> float32 (3, 160, 160), giá trị khoảng [-1, 1]."""
    if not isinstance(crop_rgb, np.ndarray) or crop_rgb.dtype != np.uint8:
        raise ValueError("crop phải là mảng numpy uint8")
    if crop_rgb.ndim != 3 or crop_rgb.shape[2] != 3 or crop_rgb.size == 0:
        raise ValueError(f"crop phải có dạng (H, W, 3), nhận được {crop_rgb.shape}")
    face = cv2.resize(crop_rgb, FACENET_SIZE, interpolation=cv2.INTER_AREA)
    # Đúng phép chuẩn hoá mà bộ trọng số đã được huấn luyện (fixed_image_standardization).
    return (face.transpose(2, 0, 1).astype(np.float32) - 127.5) / 128.0


def squared_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Bình phương khoảng cách Euclid giữa các vector đơn vị, trong [0, 4]; nhỏ = giống nhau.

    a: (512,) hoặc (N, 512); b: (512,) hoặc (M, 512). Trả về số, (N,), (M,) hoặc (N, M).
    """
    return np.clip(2.0 - 2.0 * (np.asarray(a) @ np.asarray(b).T), 0.0, 4.0)


class FaceEmbedder:
    def __init__(self, net=None) -> None:
        """net: mạng nhận tensor (N, 3, 160, 160) trả (N, 512); None = nạp InceptionResnetV1."""
        import torch  # import trễ để module nhẹ khi chỉ cần squared_distance

        self._torch = torch
        if net is None:
            from facenet_pytorch import InceptionResnetV1

            net = InceptionResnetV1(pretrained=PRETRAINED)
        self.net = net.eval()

    def warmup(self) -> None:
        """Lần suy luận đầu chậm hơn; gọi khi khởi động để người dùng đầu tiên không phải chờ."""
        self.embed(np.zeros((*FACENET_SIZE, 3), dtype=np.uint8))

    def embed_batch(self, crops_rgb: Sequence[np.ndarray], batch_size: int = 8) -> np.ndarray:
        """Nhiều crop -> (N, 512) float32, mỗi hàng có độ dài 1."""
        if batch_size < 1:
            raise ValueError("batch_size phải >= 1")
        out = [np.empty((0, EMBEDDING_DIM), dtype=np.float32)]
        for i in range(0, len(crops_rgb), batch_size):
            x = np.stack([preprocess(c) for c in crops_rgb[i:i + batch_size]])
            with self._torch.inference_mode():
                z = self.net(self._torch.from_numpy(x)).numpy()
            if z.shape != (len(x), EMBEDDING_DIM) or not np.isfinite(z).all():
                raise RuntimeError(f"Đầu ra FaceNet không hợp lệ: {z.shape}")
            out.append(z / np.linalg.norm(z, axis=1, keepdims=True))
        return np.concatenate(out).astype(np.float32)

    def embed(self, crop_rgb: np.ndarray) -> np.ndarray:
        """Một crop -> (512,)."""
        return self.embed_batch([crop_rgb])[0]

    def embed_face(self, face: DetectedFace) -> np.ndarray:
        return self.embed(face.crop)

    def embed_decision(self, decision: "Decision") -> np.ndarray:
        """Vector của lần thử đã qua PAD. Từ chối spoof/retry để không ai bỏ qua PAD do nhầm."""
        if decision.label != "real" or decision.best_face is None:
            raise ValueError(f"Chỉ nhận diện khi PAD kết luận 'real' (đang là '{decision.label}')")
        return self.embed_face(decision.best_face)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--people", type=Path, nargs="+", required=True,
                   help="mỗi thư mục chứa crop mặt của một người khác nhau")
    p.add_argument("--max-images", type=int, default=10, help="số ảnh tối đa mỗi người, rải đều")
    args = p.parse_args()
    if args.max_images < 1:
        p.error("--max-images phải >= 1")

    t0 = time.perf_counter()
    embedder = FaceEmbedder()
    embedder.warmup()
    print(f"Nạp mạng + khởi động: {time.perf_counter() - t0:.1f} giây")

    vectors, owner, times = [], [], []
    for k, folder in enumerate(args.people):
        paths = sorted(f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        if not paths:
            raise SystemExit(f"Không có ảnh trong {folder}")
        picked = np.unique(np.linspace(0, len(paths) - 1, args.max_images).astype(int))
        for i in picked:
            crop = read_image_rgb(paths[i])
            t0 = time.perf_counter()
            vectors.append(embedder.embed(crop))
            times.append((time.perf_counter() - t0) * 1e3)
            owner.append(k)
    z, owner = np.stack(vectors), np.array(owner)
    print(f"{len(z)} ảnh, {len(args.people)} người, vector {z.shape[1]} chiều, "
          f"trung vị {np.median(times):.0f} ms/ảnh")

    d = squared_distance(z, z)
    upper = np.triu(np.ones_like(d, dtype=bool), 1)
    same = owner[:, None] == owner[None, :]
    for name, mask in (("Cùng người", upper & same), ("Khác người", upper & ~same)):
        if mask.any():
            v = d[mask]
            print(f"{name}: d² nhỏ nhất {v.min():.3f}, trung vị {np.median(v):.3f}, lớn nhất {v.max():.3f}")


if __name__ == "__main__":
    main()
