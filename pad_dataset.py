"""Đọc và cache đặc trưng PAD cho MSU-MFSD và CASIA-FASD (ảnh crop mặt, đã chia Train/Val/Test).

Cách dùng:
    from pad_dataset import load_features
    d = load_features("Train", "lbp+ida", "casia", frame_step=3)
    d.X          # (N, D) float32
    d.y          # real = 1, spoof/attack = 0 (cùng quy ước với svm_lbp.py)
    d.groups     # subject, dùng cho GroupKFold
    d.video      # khoá nhóm video, dùng cho pad_decision / đánh giá theo video

Với mỗi (dataset, split, frame_step), đặc trưng của cả bốn khối được trích MỘT lần rồi lưu .npz:
    lbp_ycbcr 177 | lbp_hsv 177 | ida 121 | moire 4
`mode` chỉ ghép lại các khối này nên đổi cấu hình ablation không phải trích lại.
Mode là các token nối bằng "+": ycbcr, hsv, lbp (= ycbcr + hsv), ida, moire.
Ví dụ: "lbp", "ida", "lbp+ida", "lbp+ida+moire".

Lưu ý:
- Dataset chỉ có crop mặt từ MTCNN, không có context_crop, nên IDA và moiré chạy trên chính crop này.
- Cache tự bị bỏ nếu danh sách ảnh đổi hoặc mã nguồn đặc trưng (ida_features.py, hàm LBP) đổi.
- Thêm thư mục feature_cache/ vào .gitignore.

Dữ liệu Picamera tự thu ("picam", do capture_picam.py tạo) gồm khung ĐẦY ĐỦ nên cần cắt mặt trước:
    python pad_dataset.py --crop-picam            # dataset/picam -> dataset/picam_crops
    d = load_features("All", "lbp", "picam", frame_step=3)
- Cắt bằng đúng cấu hình của pipeline.py (detect_width=320, min_face_size=40, min_confidence=0.90).
- picam_crops/face/...    crop sát mặt (dùng cho LBP/IDA/moiré, cùng cách tính với CASIA/MSU)
  picam_crops/context/... context_crop (để dành cho IDA đúng thiết kế, chưa dùng)
  mỗi thư mục video trong face/ có detections.csv: bbox, landmark, face_px, lý do gate từng khung
  (khung không có mặt vẫn có dòng, không có crop).
- Không chia Train/Val/Test (đánh giá LOSO theo người), nên split luôn là "All".
- PadData.camera của picam là điều kiện thu "<light>_<dist>", attack là kind.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import logging
import os
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

import ida_features as _ida_module
from ida_features import IDA_DIM, MOIRE_DIM, moire_features
from ida_features import ida_features as compute_ida
from svm_lbp import (
    IMAGE_SIZE, LBP_BINS, _uniform_lbp_lookup, extract_lbp_features, lbp_histogram,
)

SPLITS = ("Train", "Val", "Test")
DATASETS = ("msu", "casia")          # dataset công khai, có Train/Val/Test
PICAM = "picam"                      # dữ liệu tự thu, split duy nhất "All"
ALL_DATASETS = (*DATASETS, PICAM)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}

_HERE = Path(__file__).resolve().parent
DEFAULT_PICAM_RAW = Path(os.environ.get("PAD_PICAM_RAW", _HERE / "dataset" / "picam"))
DEFAULT_PICAM_CROPS = Path(os.environ.get("PAD_PICAM_CROPS", _HERE / "dataset" / "picam_crops"))
DEFAULT_ROOTS = {
    "msu": Path(os.environ.get("PAD_MSU_ROOT", _HERE / "dataset" / "MSU-MFSD")),
    "casia": Path(os.environ.get("PAD_CASIA_ROOT", _HERE / "dataset" / "CASIA-FASD")),
    PICAM: DEFAULT_PICAM_CROPS / "face",
}
DEFAULT_CACHE_DIR = _HERE / "feature_cache"

# Cấu hình cắt mặt cho picam: PHẢI giống pipeline.PipelineConfig mặc định.
PICAM_CROP_CONFIG = {
    "detect_width": 320, "min_face_size": 40, "min_confidence": 0.90, "context_scale": 1.5,
}
PICAM_KINDS = ("real", "print", "phone_photo", "phone_video", "laptop")

LBP_HALF = LBP_BINS * 3  # 3 kênh x 59 bin
BLOCK_ORDER = ("lbp_ycbcr", "lbp_hsv", "ida", "moire")
BLOCK_DIMS = {"lbp_ycbcr": LBP_HALF, "lbp_hsv": LBP_HALF, "ida": IDA_DIM, "moire": MOIRE_DIM}
TOKEN_BLOCKS = {
    "ycbcr": ("lbp_ycbcr",),
    "hsv": ("lbp_hsv",),
    "lbp": ("lbp_ycbcr", "lbp_hsv"),
    "ida": ("ida",),
    "moire": ("moire",),
}


# ----------------------------------------------------------------------------
# Parse tên thư mục / tên file
# ----------------------------------------------------------------------------
_MSU_RE = re.compile(
    r"^(attack|real)_(client\d+)_(android|laptop)_SD_"
    r"(?:(ipad_video|iphone_video|printed_photo)_)?scene01$"
)
_CASIA_RE = re.compile(r"^s(\d+)v(HR_\d|\d)f(\d+)")
_CASIA_REAL = {"1", "2", "HR_1"}
# Theo trí nhớ, cần đối chiếu README gốc của CASIA-FASD trước khi ghi vào báo cáo.
_CASIA_ATTACK = {
    "3": "warped", "4": "warped", "HR_2": "warped",
    "5": "cut", "6": "cut", "HR_3": "cut",
    "7": "replay", "8": "replay", "HR_4": "replay",
}


def parse_msu(video_dir: Path) -> Dict:
    """Một video MSU = một thư mục. Trả về label (real=1), subject, video_id, camera, attack_type."""
    name = Path(video_dir).name
    m = _MSU_RE.match(name)
    if not m:
        raise ValueError(f"MSU: tên thư mục không khớp quy ước: {name}")
    kind, subject, camera, attack = m.groups()
    if (kind == "attack") != (attack is not None):
        raise ValueError(f"MSU: loại tấn công không khớp nhãn lớp: {name}")
    return {
        "label": 1 if kind == "real" else 0,
        "subject": subject,
        "video_id": name,
        "camera": camera,
        "attack_type": attack or "real",
        "frame": 0,
    }


def parse_casia(path: Path) -> Dict:
    """Mã video nằm trong tên file. 'camera' ở đây là chất lượng: low (video lẻ), normal (chẵn), high (HR)."""
    name = Path(path).name
    m = _CASIA_RE.match(name)
    if not m:
        raise ValueError(f"CASIA: tên file không khớp quy ước: {name}")
    subj, code, frame = m.groups()
    if code not in _CASIA_REAL and code not in _CASIA_ATTACK:
        raise ValueError(f"CASIA: mã video lạ '{code}' trong {name}")
    subject = f"s{subj}"
    label = 1 if code in _CASIA_REAL else 0
    if code.startswith("HR"):
        quality = "high"
    else:
        quality = "low" if int(code) % 2 else "normal"
    return {
        "label": label,
        "subject": subject,
        "video_id": f"{subject}_v{code}",
        "camera": quality,
        "attack_type": "real" if label else _CASIA_ATTACK[code],
        "frame": int(frame),
    }


_PICAM_RE = re.compile(
    r"^([A-Za-z0-9]+)_(" + "|".join(PICAM_KINDS) + r")_([A-Za-z0-9]+)_([A-Za-z0-9]+)_t(\d+)$"
)


def parse_picam(video_dir: Path) -> Dict:
    """Tên thư mục video do capture_picam.py đặt: <subject>_<kind>_<light>_<dist>_t<NN>.

    'camera' là điều kiện thu "<light>_<dist>" (cùng một Picamera), 'attack_type' là kind.
    """
    name = Path(video_dir).name
    m = _PICAM_RE.match(name)
    if not m:
        raise ValueError(f"picam: tên thư mục không khớp quy ước: {name}")
    subject, kind, light, dist, _take = m.groups()
    return {
        "label": 1 if kind == "real" else 0,
        "subject": subject,
        "video_id": name,
        "camera": f"{light}_{dist}",
        "attack_type": kind,
        "frame": 0,
    }


# ----------------------------------------------------------------------------
# Liệt kê ảnh (đã lấy mẫu theo frame_step trong từng video)
# ----------------------------------------------------------------------------
def _is_image(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in IMAGE_EXTS


def _list_msu(root: Path, split: str, step: int) -> List[Dict]:
    items: List[Dict] = []
    for cls, want in (("attack", 0), ("real", 1)):
        cdir = root / split / cls
        if not cdir.is_dir():
            raise NotADirectoryError(f"Thiếu thư mục: {cdir}")
        for vdir in sorted(p for p in cdir.iterdir() if p.is_dir()):
            meta = parse_msu(vdir)
            if meta["label"] != want:
                raise ValueError(f"{vdir}: nhãn theo tên không khớp thư mục lớp '{cls}'")
            frames = sorted(f for f in vdir.iterdir() if _is_image(f))
            for f in frames[::step]:
                items.append({**meta, "path": f})
    return items


def _list_casia(root: Path, split: str, step: int) -> List[Dict]:
    items: List[Dict] = []
    for cls, want in (("spoof", 0), ("real", 1)):
        cdir = root / split / cls
        if not cdir.is_dir():
            raise NotADirectoryError(f"Thiếu thư mục: {cdir}")
        for sdir in sorted(p for p in cdir.iterdir() if p.is_dir()):
            by_video: Dict[str, List[Tuple[int, Path, Dict]]] = {}
            for f in sdir.iterdir():
                if not _is_image(f):
                    continue
                meta = parse_casia(f)
                if meta["subject"] != sdir.name:
                    raise ValueError(f"{f}: subject trong tên file khác thư mục '{sdir.name}'")
                if meta["label"] != want:
                    raise ValueError(f"{f}: nhãn theo mã video không khớp thư mục lớp '{cls}'")
                by_video.setdefault(meta["video_id"], []).append((meta["frame"], f, meta))
            for vid in sorted(by_video):
                for _, f, meta in sorted(by_video[vid], key=lambda t: t[0])[::step]:
                    items.append({**meta, "path": f})
    return items


def _picam_video_dirs(root: Path) -> List[Tuple[Path, Dict]]:
    """Các thư mục video trong <root>/<real|spoof>/<subject>/, đã kiểm tra nhãn và subject."""
    out = []
    for cls, want in (("spoof", 0), ("real", 1)):
        cdir = root / cls
        if not cdir.is_dir():
            continue  # có thể chưa thu loại này
        for sdir in sorted(p for p in cdir.iterdir() if p.is_dir()):
            for vdir in sorted(p for p in sdir.iterdir() if p.is_dir()):
                meta = parse_picam(vdir)
                if meta["label"] != want:
                    raise ValueError(f"{vdir}: kind không khớp thư mục lớp '{cls}'")
                if meta["subject"] != sdir.name:
                    raise ValueError(f"{vdir}: subject trong tên khác thư mục '{sdir.name}'")
                out.append((vdir, meta))
    if not out:
        raise ValueError(f"Không có video picam nào trong {root}")
    return out


def _list_picam(root: Path, split: str, step: int) -> List[Dict]:
    if split != "All":
        raise ValueError("picam không chia Train/Val/Test (đánh giá LOSO); dùng split='All'")
    items: List[Dict] = []
    for vdir, meta in _picam_video_dirs(root):
        frames = sorted(f for f in vdir.iterdir() if _is_image(f))
        for f in frames[::step]:
            items.append({**meta, "path": f})
    return items


_LISTERS = {"msu": _list_msu, "casia": _list_casia, PICAM: _list_picam}


def _check_structure(dataset: str, items: List[Dict]) -> None:
    """Cảnh báo (không dừng) nếu subject thiếu video: CASIA 3 real + 9 spoof, MSU 2 real + 6 attack."""
    if dataset == PICAM:
        return  # số video mỗi người thay đổi theo đợt thu; crop_picam in bảng tóm tắt
    want_real, want_spoof = {"casia": (3, 9), "msu": (2, 6)}[dataset]
    by_subject: Dict[str, Dict[int, set]] = {}
    for it in items:
        by_subject.setdefault(it["subject"], {}).setdefault(it["label"], set()).add(it["video_id"])
    problems = []
    for subject, v in sorted(by_subject.items()):
        n_real, n_spoof = len(v.get(1, ())), len(v.get(0, ()))
        if (n_real, n_spoof) != (want_real, want_spoof):
            problems.append(f"{subject}: real={n_real}/{want_real}, spoof={n_spoof}/{want_spoof}")
    if problems:
        logging.warning("Cấu trúc %s bất thường ở %d subject: %s", dataset, len(problems), "; ".join(problems[:8]))


# ----------------------------------------------------------------------------
# Trích đặc trưng
# ----------------------------------------------------------------------------
def _extract_one(path: str):
    """Trả về ((lbp_ycbcr, lbp_hsv, ida, moire), None) hoặc (None, thông_báo_lỗi)."""
    try:
        cv2.setNumThreads(1)
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("không đọc được ảnh")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        lbp = extract_lbp_features(rgb, "both")  # [Y, Cb, Cr, H, S, V] -> 177 + 177
        return (lbp[:LBP_HALF], lbp[LBP_HALF:], compute_ida(rgb), moire_features(rgb)), None
    except Exception as error:  # ảnh hỏng không được làm dừng cả lượt trích
        return None, f"{path}: {error}"


def _extract_all(paths: List[str], n_jobs: int) -> List:
    total, results = len(paths), []
    pool = None if n_jobs <= 1 else ProcessPoolExecutor(max_workers=n_jobs)
    try:
        it = map(_extract_one, paths) if pool is None else pool.map(_extract_one, paths, chunksize=64)
        for i, r in enumerate(it, 1):
            results.append(r)
            if i % 5000 == 0 or i == total:
                print(f"  {i}/{total}", flush=True)
    finally:
        if pool is not None:
            pool.shutdown()
    return results


def _signature() -> str:
    """Đổi khi mã nguồn đặc trưng đổi (kể cả sửa chú thích trong ida_features.py: chấp nhận được)."""
    h = hashlib.sha1()
    h.update(Path(_ida_module.__file__).read_bytes())
    for fn in (extract_lbp_features, lbp_histogram, _uniform_lbp_lookup):
        h.update(inspect.getsource(fn).encode())
    h.update(repr((IMAGE_SIZE, LBP_BINS)).encode())
    return h.hexdigest()[:16]


def _cache_file(cache_dir: Path, dataset: str, split: str, step: int) -> Path:
    return cache_dir / f"{dataset}_{split.lower()}_step{step}.npz"


def _read_cache(file: Path, sig: str, phash: str) -> Optional[Dict[str, np.ndarray]]:
    if not file.is_file():
        return None
    try:
        with np.load(file, allow_pickle=False) as z:
            if str(z["sig"]) != sig or str(z["phash"]) != phash:
                print(f"Cache cũ ({file.name}), trích lại.")
                return None
            return {k: z[k] for k in z.files}
    except Exception as error:
        print(f"Không đọc được cache {file.name} ({error}), trích lại.")
        return None


def _build(
    dataset: str, split: str, root: Path, step: int, n_jobs: int, sig: str, phash: str,
    items: List[Dict],
) -> Dict[str, np.ndarray]:
    print(f"Trích đặc trưng {dataset}/{split}: {len(items)} ảnh, {n_jobs} tiến trình")
    results = _extract_all([str(it["path"]) for it in items], n_jobs)
    kept = [(it, r[0]) for it, r in zip(items, results) if r[0] is not None]
    failed = [r[1] for r in results if r[0] is None]
    if failed:
        print(f"Bỏ {len(failed)} ảnh lỗi, ví dụ: {failed[:3]}")
    if not kept:
        raise ValueError(f"Không trích được ảnh nào trong {dataset}/{split}")
    data: Dict[str, np.ndarray] = {
        f"b_{name}": np.stack([feats[i] for _, feats in kept]).astype(np.float32)
        for i, name in enumerate(BLOCK_ORDER)
    }
    data["y"] = np.array([it["label"] for it, _ in kept], dtype=np.int64)
    for key in ("subject", "video_id", "camera", "attack_type"):
        data[key] = np.array([it[key] for it, _ in kept])
    data["path"] = np.array([it["path"].relative_to(root).as_posix() for it, _ in kept])
    data["sig"], data["phash"] = np.array(sig), np.array(phash)
    return data


# ----------------------------------------------------------------------------
# API chính
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class PadData:
    X: np.ndarray
    y: np.ndarray        # real = 1, spoof = 0
    subject: np.ndarray
    video: np.ndarray    # MSU: tên thư mục; CASIA: "<subject>_v<mã>"
    camera: np.ndarray   # MSU: android/laptop; CASIA: low/normal/high
    attack: np.ndarray   # "real" hoặc loại tấn công
    path: np.ndarray
    mode: str

    @property
    def groups(self) -> np.ndarray:
        return self.subject


def resolve_mode(mode: str) -> Tuple[str, ...]:
    tokens = mode.lower().replace("é", "e").replace(" ", "").split("+")
    blocks = set()
    for tok in tokens:
        if tok not in TOKEN_BLOCKS:
            raise ValueError(f"Token '{tok}' không hợp lệ; chọn trong {sorted(TOKEN_BLOCKS)}")
        blocks.update(TOKEN_BLOCKS[tok])
    return tuple(b for b in BLOCK_ORDER if b in blocks)


def load_features(
    split: str,
    mode: str,
    dataset: str,
    *,
    root: Optional[Path] = None,
    frame_step: int = 1,
    cache_dir: Optional[Path] = None,
    n_jobs: Optional[int] = None,
    rebuild: bool = False,
) -> PadData:
    """Đặc trưng của một tập (Train/Val/Test) của 'msu' hoặc 'casia', hoặc toàn bộ 'picam' (split='All').

    frame_step=k: lấy 1 khung trong mỗi k khung của từng video (k=1: lấy hết).
    Dùng cùng frame_step cho mọi cấu hình khi so sánh ablation.
    Với picam: đọc crop đã cắt bằng crop_picam(); khung không có mặt không có crop nên không có mặt ở đây.
    """
    split = split.capitalize()
    dataset = dataset.lower()
    if dataset not in ALL_DATASETS:
        raise ValueError(f"dataset phải thuộc {ALL_DATASETS}")
    if dataset == PICAM:
        if split != "All":
            raise ValueError("picam dùng split='All' (đánh giá LOSO theo người)")
    elif split not in SPLITS:
        raise ValueError(f"split phải thuộc {SPLITS}")
    if frame_step < 1:
        raise ValueError("frame_step phải >= 1")
    blocks = resolve_mode(mode)

    root = Path(root) if root is not None else DEFAULT_ROOTS[dataset]
    cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    n_jobs = n_jobs if n_jobs is not None else max(1, (os.cpu_count() or 2) - 1)

    items = _LISTERS[dataset](root, split, frame_step)
    if not items:
        raise ValueError(f"Không có ảnh nào trong {root / split}")
    sig = _signature()
    phash = hashlib.sha1(
        "\n".join(it["path"].relative_to(root).as_posix() for it in items).encode()
    ).hexdigest()

    file = _cache_file(cache_dir, dataset, split, frame_step)
    data = None if rebuild else _read_cache(file, sig, phash)
    if data is None:
        _check_structure(dataset, items)
        data = _build(dataset, split, root, frame_step, n_jobs, sig, phash, items)
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = file.with_name(file.stem + ".tmp.npz")
        np.savez(tmp, **data)
        os.replace(tmp, file)

    return PadData(
        X=np.concatenate([data[f"b_{b}"] for b in blocks], axis=1),
        y=data["y"],
        subject=data["subject"],
        video=data["video_id"],
        camera=data["camera"],
        attack=data["attack_type"],
        path=np.array([str(root / p) for p in data["path"]]),
        mode=mode,
    )


# ----------------------------------------------------------------------------
# Cắt mặt cho dữ liệu picam (khung đầy đủ -> crop như CASIA/MSU)
# ----------------------------------------------------------------------------
DETECTION_FIELDS = (
    "frame", "detected", "x", "y", "w", "h", "confidence", "face_px",
    "left_eye_x", "left_eye_y", "right_eye_x", "right_eye_y", "nose_x", "nose_y",
    "mouth_left_x", "mouth_left_y", "mouth_right_x", "mouth_right_y",
    "gate_reason", "sharpness", "brightness",
)


def _write_png(path: Path, rgb: np.ndarray) -> None:
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Không ghi được {path}")


def crop_picam(
    raw_root: Path = DEFAULT_PICAM_RAW,
    crop_root: Path = DEFAULT_PICAM_CROPS,
    rebuild: bool = False,
) -> None:
    """Cắt mặt mọi video trong raw_root bằng PICAM_CROP_CONFIG, ghi vào crop_root/{face,context}.

    Video đã cắt đủ khung thì bỏ qua (trừ khi rebuild). Đổi cấu hình cắt thì phải rebuild.
    gate_reason dùng GATE_DEFAULTS của svm_lbp (trống = đạt gate); không lọc khung ở bước này.
    """
    from facenet_pytorch import MTCNN

    from face_detector import LANDMARK_NAMES, FaceDetector, read_image_rgb
    from svm_lbp import GATE_DEFAULTS, quality_check

    raw_root, crop_root = Path(raw_root), Path(crop_root)
    cfg_file = crop_root / "crop_config.json"
    config = {**PICAM_CROP_CONFIG, "gate": {k: list(v) if isinstance(v, tuple) else v
                                            for k, v in GATE_DEFAULTS.items()}}
    if cfg_file.is_file() and not rebuild:
        old = json.loads(cfg_file.read_text(encoding="utf-8"))
        if old != config:
            raise SystemExit(
                f"Cấu hình cắt đã đổi so với {cfg_file}:\n  cũ {old}\n  mới {config}\n"
                "Chạy lại với --rebuild (sẽ cắt lại toàn bộ)."
            )
    crop_root.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")

    detector = FaceDetector(
        MTCNN(keep_all=True, min_face_size=PICAM_CROP_CONFIG["min_face_size"]),
        min_confidence=PICAM_CROP_CONFIG["min_confidence"],
        context_scale=PICAM_CROP_CONFIG["context_scale"],
        detect_width=PICAM_CROP_CONFIG["detect_width"],
    )
    summary = []
    for vdir, meta in _picam_video_dirs(raw_root):
        rel = vdir.relative_to(raw_root)
        face_dir, ctx_dir = crop_root / "face" / rel, crop_root / "context" / rel
        frames = sorted(f for f in vdir.iterdir() if _is_image(f))
        det_file = face_dir / "detections.csv"
        if det_file.is_file() and not rebuild:
            with det_file.open(encoding="utf-8") as f:
                if sum(1 for _ in f) - 1 == len(frames):
                    continue
        for d in (face_dir, ctx_dir):
            if d.exists():
                for old in d.iterdir():
                    old.unlink()
            d.mkdir(parents=True, exist_ok=True)

        rows, n_face, n_gate = [], 0, 0
        for fpath in frames:
            face = detector.detect_largest(read_image_rgb(fpath))
            row = {k: "" for k in DETECTION_FIELDS}
            row.update(frame=fpath.name, detected=int(face is not None))
            if face is not None:
                n_face += 1
                _write_png(face_dir / fpath.name, face.crop)
                _write_png(ctx_dir / fpath.name, face.context_crop)
                x, y, w, h = face.bbox
                reason, m = quality_check(face.crop, GATE_DEFAULTS, face.face_size, face.landmarks)
                n_gate += reason is None
                row.update(x=x, y=y, w=w, h=h, confidence=round(face.confidence, 4),
                           face_px=face.face_size, gate_reason=reason or "",
                           sharpness=round(m.get("sharpness", float("nan")), 2),
                           brightness=round(m.get("brightness", float("nan")), 2))
                for name in LANDMARK_NAMES:
                    if name in face.landmarks:
                        lx, ly = face.landmarks[name]
                        row[f"{name}_x"], row[f"{name}_y"] = round(lx, 2), round(ly, 2)
            rows.append(row)
        tmp = det_file.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=DETECTION_FIELDS)
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, det_file)  # ghi cuối cùng: có detections.csv đủ dòng = video đã cắt xong
        n = len(frames)
        summary.append((meta["video_id"], n, n_face, n_gate))
        print(f"  {meta['video_id']:<45} {n:4d} khung, có mặt {n_face / n:6.1%}, qua gate {n_gate / n:6.1%}",
              flush=True)

    print(f"Đã cắt {len(summary)} video mới vào {crop_root}" if summary else "Không có video mới để cắt.")
    _picam_report(crop_root / "face")


def _picam_report(face_root: Path) -> None:
    """Bảng số video mỗi người theo kind, để thấy ai còn thiếu."""
    if not face_root.is_dir():
        return
    table: Dict[str, Dict[str, int]] = {}
    for _, meta in _picam_video_dirs(face_root):
        table.setdefault(meta["subject"], {}).setdefault(meta["attack_type"], 0)
        table[meta["subject"]][meta["attack_type"]] += 1
    print("\nSố video đã cắt theo người:")
    print(f"  {'subject':<8}" + "".join(f"{k:>13}" for k in PICAM_KINDS))
    for subject in sorted(table):
        print(f"  {subject:<8}" + "".join(f"{table[subject].get(k, 0):>13}" for k in PICAM_KINDS))


def main() -> None:
    p = argparse.ArgumentParser(description="Trích và cache đặc trưng PAD (Color LBP, IDA, moiré).")
    p.add_argument("--dataset", choices=(*ALL_DATASETS, "all"), default="all",
                   help="'all' = msu + casia; picam phải chọn riêng")
    p.add_argument("--split", choices=(*SPLITS, "all"), default="all")
    p.add_argument("--mode", default="lbp+ida+moire", help="chỉ để in kích thước; cache luôn chứa đủ khối")
    p.add_argument("--frame-step", type=int, default=1)
    p.add_argument("--root", type=Path, default=None, help="chỉ dùng khi chọn một dataset")
    p.add_argument("--jobs", type=int, default=None)
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--crop-picam", action="store_true",
                   help="cắt mặt dữ liệu picam (dataset/picam -> dataset/picam_crops) rồi thoát")
    p.add_argument("--picam-raw", type=Path, default=DEFAULT_PICAM_RAW)
    p.add_argument("--picam-crops", type=Path, default=DEFAULT_PICAM_CROPS)
    args = p.parse_args()
    if args.crop_picam:
        crop_picam(args.picam_raw, args.picam_crops, rebuild=args.rebuild)
        return
    if args.root is not None and args.dataset == "all":
        p.error("--root cần đi kèm --dataset msu, casia hoặc picam")

    for dataset in DATASETS if args.dataset == "all" else (args.dataset,):
        splits = ("All",) if dataset == PICAM else (SPLITS if args.split == "all" else (args.split,))
        for split in splits:
            d = load_features(
                split, args.mode, dataset, root=args.root, frame_step=args.frame_step,
                n_jobs=args.jobs, rebuild=args.rebuild,
            )
            print(
                f"{dataset}/{split} [{args.mode}] X={d.X.shape} real={int((d.y == 1).sum())} "
                f"spoof={int((d.y == 0).sum())} subjects={len(set(d.subject))} videos={len(set(d.video))}"
            )


if __name__ == "__main__":
    main()
