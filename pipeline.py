"""Pipeline chống giả mạo cho một lần thử mở khoá (chạy trên Pi hoặc PC).

Mỗi khung:  phát hiện mặt (MTCNN trên ảnh thu nhỏ, crop từ khung gốc)
            -> quality gate -> Color LBP -> SVM PAD -> điểm khung
Một lần thử: gom điểm của các khung đạt gate (cùng một khuôn mặt) -> hợp nhất -> quyết định
            'real' / 'spoof' / 'retry'.
'retry' = không đủ khung đạt chất lượng (hoặc điểm quá sát ngưỡng): yêu cầu thử lại, KHÔNG
coi là tấn công. Kèm lời nhắc cho người dùng (lại gần, nhìn thẳng, đủ sáng...).

Cấu hình mặc định là cấu hình đã chốt trên Pi (28/11/2026): khung 640x480 từ sensor 1640x1232,
detect_width=320, min_face_size=40, gate min_face_px 80 theo khung 640, N=3 khung.

Decision.best_face là crop nét nhất đã qua PAD; --embed đưa crop này qua FaceNet
(face_embedder.py) khi kết quả là 'real'; --users <CSDL> nhận diện tiếp bằng face_recognizer.py.
Chưa gồm: motion từ landmark, điều khiển khoá.

Ví dụ:
    # Trên Pi (venv env2), thử trực tiếp bằng Picamera2, 5 lần thử:
    python pipeline.py --camera --attempts 5 --pad-model results_pimodel/models/pad_casia_lbp.joblib
    # Chạy trên một thư mục khung đầy đủ (ví dụ một video do capture_picam.py thu):
    python pipeline.py --frames dataset/picam/real/p01/p01_real_indoor_50cm_t01 \
        --pad-model results_pimodel/models/pad_casia_lbp.joblib
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional

import numpy as np

from face_detector import DetectedFace, FaceDetector, read_image_rgb
from svm_lbp import load_pad, quality_check, score_frame

FUSIONS = ("median", "mean", "weighted")
HINTS = {  # lý do -> lời nhắc cho người dùng
    "no_face": "Không thấy khuôn mặt, hãy đứng trước camera.",
    "too_small": "Hãy lại gần camera hơn.",
    "not_frontal": "Hãy nhìn thẳng vào camera.",
    "blurry": "Hãy giữ yên đầu.",
    "too_dark": "Ánh sáng quá tối.",
    "too_bright": "Ánh sáng quá chói.",
    "face_changed": "Chỉ một người đứng trước camera.",
    "uncertain": "Chưa chắc chắn, hãy thử lại.",
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass
class PipelineConfig:
    detect_width: Optional[int] = 320   # None = MTCNN chạy trên khung gốc
    min_face_size: int = 40             # theo ảnh đã thu nhỏ về detect_width
    min_confidence: float = 0.90
    n_good: int = 3                     # số khung đạt gate cần để quyết định
    max_frames: int = 10                # quá số khung này mà chưa đủ n_good -> retry
    fusion: str = "median"              # median | mean | weighted (trọng số theo độ nét)
    threshold: Optional[float] = None   # None = dùng ngưỡng trong file model
    margin: float = 0.0                 # |điểm - ngưỡng| < margin -> retry ("uncertain")
    min_iou: float = 0.3                # mặt khung sau lệch quá xa khung trước -> bắt đầu lại
    gate: Optional[Dict] = None         # None = dùng gate trong file model

    def __post_init__(self) -> None:
        if self.fusion not in FUSIONS:
            raise ValueError(f"fusion phải thuộc {FUSIONS}")
        if self.n_good < 1 or self.max_frames < self.n_good:
            raise ValueError("cần 1 <= n_good <= max_frames")


@dataclass
class FrameResult:
    face: Optional[DetectedFace]
    reason: Optional[str]          # None = đạt gate và đã chấm điểm
    score: Optional[float]
    metrics: Dict[str, float]
    timings_ms: Dict[str, float]


@dataclass
class Decision:
    label: str                     # real | spoof | retry
    score: float                   # điểm hợp nhất (nan nếu không đủ khung)
    threshold: float
    n_used: int                    # số khung đạt gate đã dùng
    n_seen: int                    # số khung đã xét
    reason: Optional[str]          # lý do retry chính
    hint: Optional[str]
    frame_scores: List[float] = field(default_factory=list)
    reasons: Dict[str, int] = field(default_factory=dict)
    timings_ms: Dict[str, float] = field(default_factory=dict)  # tổng theo khối
    best_face: Optional[DetectedFace] = None

    def summary(self) -> Dict:
        return {
            "label": self.label, "score": None if np.isnan(self.score) else round(self.score, 4),
            "threshold": round(self.threshold, 4), "n_used": self.n_used, "n_seen": self.n_seen,
            "reason": self.reason, "hint": self.hint,
            "frame_scores": [round(s, 4) for s in self.frame_scores],
            "reasons": self.reasons,
            "timings_ms": {k: round(v, 1) for k, v in self.timings_ms.items()},
        }


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def fuse(scores: List[float], sharpness: List[float], method: str, min_blur: float) -> float:
    s = np.asarray(scores, dtype=float)
    if method == "median":
        return float(np.median(s))
    if method == "mean":
        return float(s.mean())
    # weighted: khung càng nét càng nặng ký, chặn ở 3 lần ngưỡng mờ để một khung không lấn át.
    w = np.clip(np.asarray(sharpness, dtype=float) / max(min_blur, 1e-6), 1.0, 3.0)
    return float(np.sum(w * s) / np.sum(w))


class PadPipeline:
    """Gọi push(khung RGB) liên tục; trả về Decision khi đủ khung hoặc hết max_frames."""

    def __init__(self, artifact: dict, config: PipelineConfig | None = None,
                 detector: FaceDetector | None = None) -> None:
        self.artifact = artifact
        self.config = config or PipelineConfig()
        cfg = self.config
        self.threshold = float(cfg.threshold if cfg.threshold is not None else artifact["threshold"])
        self.gate = {**(artifact.get("gate") or {}), **(cfg.gate or {})}
        if detector is None:
            from facenet_pytorch import MTCNN

            detector = FaceDetector(
                MTCNN(keep_all=True, min_face_size=cfg.min_face_size),
                min_confidence=cfg.min_confidence, detect_width=cfg.detect_width,
            )
        self.detector = detector
        self.last_result: Optional[FrameResult] = None  # khung vừa xét, để giao diện hiển thị
        self.reset()

    def reset(self) -> None:
        self._good: List[FrameResult] = []
        self._reasons: Counter = Counter()
        self._seen = 0
        self._last_bbox = None
        self._timings: Counter = Counter()

    @property
    def n_collected(self) -> int:
        """Số khung đạt gate đã gom trong lần thử đang chạy."""
        return len(self._good)

    def process_frame(self, frame_rgb: np.ndarray) -> FrameResult:
        """Một khung -> (mặt, lý do bị loại, điểm). Không thay đổi trạng thái của lần thử."""
        t = {}
        t0 = time.perf_counter()
        face = self.detector.detect_largest(frame_rgb)
        t["detect"] = (time.perf_counter() - t0) * 1e3
        if face is None:
            return FrameResult(None, "no_face", None, {}, t)
        t0 = time.perf_counter()
        reason, metrics = quality_check(face.crop, self.gate, face.face_size, face.landmarks)
        t["gate"] = (time.perf_counter() - t0) * 1e3
        if reason is not None:
            return FrameResult(face, reason, None, metrics, t)
        t0 = time.perf_counter()
        score = score_frame(face.crop, self.artifact)
        t["pad"] = (time.perf_counter() - t0) * 1e3
        return FrameResult(face, None, score, metrics, t)

    def push(self, frame_rgb: np.ndarray) -> Optional[Decision]:
        cfg = self.config
        result = self.process_frame(frame_rgb)
        self.last_result = result
        self._seen += 1
        self._timings.update(result.timings_ms)
        if result.face is not None:
            # Mặt nhảy chỗ (người khác bước vào, đổi ảnh...): bỏ các khung đã gom, gom lại từ đầu.
            if self._last_bbox is not None and _iou(self._last_bbox, result.face.bbox) < cfg.min_iou:
                self._reasons["face_changed"] += len(self._good)
                self._good = []
            self._last_bbox = result.face.bbox
        if result.reason is None:
            self._good.append(result)
        else:
            self._reasons[result.reason] += 1

        if len(self._good) >= cfg.n_good:
            return self._decide()
        if self._seen >= cfg.max_frames:
            return self._decide()
        return None

    def _decide(self) -> Decision:
        cfg = self.config
        good = self._good
        reasons = dict(self._reasons)
        timings = dict(self._timings)
        scores = [g.score for g in good]
        if len(good) < cfg.n_good:
            reason = max(reasons, key=reasons.get) if reasons else "no_face"
            decision = Decision("retry", float("nan"), self.threshold, len(good), self._seen,
                                reason, HINTS.get(reason), scores, reasons, timings)
        else:
            sharp = [g.metrics.get("sharpness", 0.0) for g in good]
            score = fuse(scores, sharp, cfg.fusion, float(self.gate.get("min_blur_var", 40.0)))
            best = max(good, key=lambda g: g.metrics.get("sharpness", 0.0)).face
            if abs(score - self.threshold) < cfg.margin:
                decision = Decision("retry", score, self.threshold, len(good), self._seen,
                                    "uncertain", HINTS["uncertain"], scores, reasons, timings, best)
            else:
                label = "real" if score >= self.threshold else "spoof"
                decision = Decision(label, score, self.threshold, len(good), self._seen,
                                    None, None, scores, reasons, timings, best)
        self.reset()
        return decision

    def run(self, frames: Iterable[np.ndarray]) -> Optional[Decision]:
        """Đưa khung vào đến khi có quyết định. Hết khung giữa chừng -> quyết định với số khung đang có."""
        self.reset()
        for frame in frames:
            decision = self.push(frame)
            if decision is not None:
                return decision
        return self._decide() if self._seen else None


# ----------------------------------------------------------------------------
# Nguồn khung
# ----------------------------------------------------------------------------
def iter_folder(folder: Path) -> Iterator[np.ndarray]:
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not paths:
        raise SystemExit(f"Không có ảnh trong {folder}")
    for p in paths:
        yield read_image_rgb(p)


def start_picamera(size=(640, 480), sensor_size=(1640, 1232), fps=15.0,
                   lock=True, settle=3.0):
    """Mở Picamera2 với cùng cấu hình như capture_picam.py (đủ góc nhìn, khoá AE/AWB)."""
    try:
        from picamera2 import Picamera2
    except ImportError as error:
        raise SystemExit(f"Không import được picamera2 ({error}). Chạy trong venv env2.")
    cam = Picamera2()
    frame_us = int(round(1e6 / fps))
    cam.configure(cam.create_video_configuration(
        main={"size": tuple(size), "format": "BGR888"},  # mảng trả về theo thứ tự R, G, B
        sensor={"output_size": tuple(sensor_size), "bit_depth": 10},
        controls={"FrameDurationLimits": (frame_us, frame_us)},
        buffer_count=4,
    ))
    cam.start()
    locked = {}
    if lock:
        time.sleep(settle)
        md = cam.capture_metadata()
        locked = {k: md[k] for k in ("ExposureTime", "AnalogueGain", "ColourGains")}
        cam.set_controls({"AeEnable": False, "AwbEnable": False, **locked})
        time.sleep(0.5)
    return cam, locked


def iter_camera(cam) -> Iterator[np.ndarray]:
    while True:
        yield cam.capture_array("main")


def print_decision(i: int, d: Decision, t_total_ms: float) -> None:
    score = "  nan " if np.isnan(d.score) else f"{d.score:+.3f}"
    line = (f"[{i}] {d.label.upper():<5} điểm {score} (ngưỡng {d.threshold:+.3f}) "
            f"khung {d.n_used}/{d.n_seen}, {t_total_ms:.0f} ms")
    if d.hint:
        line += f" | {d.hint}"
    print(line, flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--camera", action="store_true", help="chụp trực tiếp bằng Picamera2")
    src.add_argument("--frames", type=Path, nargs="+", help="thư mục khung đầy đủ (mỗi thư mục = 1 video)")
    p.add_argument("--pad-model", type=Path, required=True, help="file .joblib do chính bạn tạo")
    p.add_argument("--attempts", type=int, default=3, help="số lần thử (camera) hoặc tối đa mỗi thư mục")
    p.add_argument("--n-good", type=int, default=3)
    p.add_argument("--max-frames", type=int, default=10)
    p.add_argument("--fusion", choices=FUSIONS, default="median")
    p.add_argument("--threshold", type=float, help="ghi đè ngưỡng trong model (ngưỡng đã hiệu chỉnh)")
    p.add_argument("--margin", type=float, default=0.0)
    p.add_argument("--detect-width", type=int, default=320, help="0 = MTCNN chạy trên khung gốc")
    p.add_argument("--min-face-size", type=int, default=40)
    p.add_argument("--no-lock", action="store_true", help="camera: không khoá AE/AWB")
    p.add_argument("--embed", action="store_true", help="tính vector FaceNet 512 chiều khi kết quả là real")
    p.add_argument("--users", type=Path, help="CSDL người dùng .npz (face_recognizer.py): nhận diện khi real")
    p.add_argument("--json", type=Path, help="ghi các quyết định ra file JSON")
    args = p.parse_args()

    config = PipelineConfig(
        detect_width=args.detect_width or None, min_face_size=args.min_face_size,
        n_good=args.n_good, max_frames=args.max_frames, fusion=args.fusion,
        threshold=args.threshold, margin=args.margin,
    )
    pipe = PadPipeline(load_pad(args.pad_model), config)
    print(f"Ngưỡng {pipe.threshold:+.4f}, gate {pipe.gate}, cấu hình {config}", flush=True)
    recognizer = None
    if args.users:
        from face_recognizer import FaceRecognizer

        if not args.users.is_file():
            p.error(f"không có {args.users}")
        recognizer = FaceRecognizer.load(args.users)
        if not recognizer.users:
            p.error(f"{args.users} chưa có người dùng nào")
        if recognizer.tau is None:
            print("CẢNH BÁO: chưa chọn ngưỡng người lạ, mọi người đều bị từ chối.")
    embedder = None
    if args.embed or recognizer is not None:
        from face_embedder import FaceEmbedder

        embedder = FaceEmbedder()
        embedder.warmup()
    results = []

    def attempt(frames: Iterator[np.ndarray], i: int, source: str) -> bool:
        t0 = time.perf_counter()
        d = pipe.run(frames)
        if d is None:
            return False
        ms = (time.perf_counter() - t0) * 1e3
        print_decision(i, d, ms)
        row = {"source": source, "attempt": i, "total_ms": round(ms, 1), **d.summary()}
        if embedder is not None and d.label == "real":
            t0 = time.perf_counter()
            z = embedder.embed_decision(d)
            row["facenet_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
            print(f"    FaceNet: vector {z.shape[0]} chiều, {row['facenet_ms']:.0f} ms", flush=True)
            if recognizer is not None:
                who = recognizer.identify(z)
                row.update(identity=who.name, candidate=who.candidate, distance=round(who.distance, 4))
                print(f"    {who.name or 'NGƯỜI LẠ'} (gần nhất {who.candidate}, d² {who.distance:.3f}, "
                      f"tau {'chưa chọn' if who.tau is None else format(who.tau, '.3f')})", flush=True)
        results.append(row)
        return True

    if args.camera:
        cam, locked = start_picamera(lock=not args.no_lock)
        if locked:
            print(f"Đã khoá camera: {locked}")
        try:
            frames = iter_camera(cam)
            pipe.run([next(frames)])  # khởi động MTCNN/SVM, không tính
            for i in range(1, args.attempts + 1):
                input(f"Lần thử {i}/{args.attempts}: đứng trước camera rồi nhấn Enter...")
                attempt(frames, i, "camera")
        finally:
            cam.stop()
            cam.close()
    else:
        for folder in args.frames:
            print(f"== {folder}")
            frames = iter_folder(folder)
            for i in range(1, args.attempts + 1):
                if not attempt(frames, i, str(folder)):
                    break

    if results:
        labels = Counter(r["label"] for r in results)
        print(f"\nTổng: {dict(labels)}")
    if args.json:
        args.json.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"Đã ghi {args.json}")


if __name__ == "__main__":
    sys.exit(main())
