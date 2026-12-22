"""Giao diện mở cửa (Tkinter) cho Luồng 2: camera -> PAD -> nhận diện -> kết quả.

Bấm "Mở cửa" (hoặc Enter) để bắt đầu một lượt:
    real  + người đã đăng ký -> ĐƯỢC PHÉP MỞ CỬA
    real  + người lạ         -> từ chối
    spoof                    -> từ chối
    retry                    -> nhắc người dùng rồi tự thử lại, tối đa --max-tries lần
Không có --users thì chỉ kiểm tra thật/giả và không bao giờ cho phép mở cửa.
CHƯA điều khiển khoá thật: giao diện chỉ hiện kết quả.

Ba luồng: luồng chính vẽ giao diện, FrameSource đọc camera, DoorWorker chạy mô hình.
Chỉ luồng chính được gọi Tkinter; DoorWorker gửi sự kiện qua hàng đợi.

Ví dụ:
    python main.py --camera --users users.npz          # Pi, Picamera2 (venv env2)
    python main.py --webcam 0 --users users.npz        # PC, để thử giao diện
    python main.py --frames <thư mục khung đầy đủ>     # phát lại một video đã thu
"""
from __future__ import annotations

import argparse
import queue
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk

from pipeline import HINTS, Decision, PadPipeline, iter_camera, iter_folder, start_picamera

DEFAULT_PAD_MODEL = Path("results_pimodel/models/pad_casia_lbp.joblib")
FPS = 15.0
RESULT_SECONDS = 6      # sau thời gian này màn hình trở về trạng thái chờ
RETRY_PAUSE = 1.0       # để người dùng kịp đọc lời nhắc trước lần thử tiếp
FRAME_TIMEOUT = 5.0     # camera không gửi khung mới quá lâu -> báo lỗi

GREEN, RED, AMBER, BLUE, GREY = "#1b7a3d", "#b3261e", "#8a5a00", "#1f5fc7", "#444444"
Frames = Iterator[np.ndarray]


# ----------------------------------------------------------------------------
# Nguồn khung
# ----------------------------------------------------------------------------
class FrameSource:
    """Đọc khung liên tục ở luồng riêng, chỉ giữ khung mới nhất."""

    def __init__(self, frames: Frames, close: Callable[[], None] = lambda: None) -> None:
        self._frames, self._close = frames, close
        self._cond = threading.Condition()
        self._frame: Optional[np.ndarray] = None
        self._seq = 0
        self._error: Optional[str] = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        error = "Nguồn hình đã dừng"
        try:
            for frame in self._frames:
                with self._cond:
                    self._frame, self._seq = frame, self._seq + 1
                    self._cond.notify_all()
                if self._stop.is_set():
                    break
        except (Exception, SystemExit) as e:  # iter_folder báo lỗi bằng SystemExit
            error = f"Lỗi nguồn hình: {e}"
        with self._cond:
            self._error = error
            self._cond.notify_all()

    def latest(self) -> Tuple[int, Optional[np.ndarray]]:
        with self._cond:
            return self._seq, self._frame

    def wait_newer(self, seq: int, timeout: float = FRAME_TIMEOUT) -> Tuple[int, np.ndarray]:
        """Chờ khung mới hơn seq, để một khung không bị chấm điểm hai lần."""
        with self._cond:
            ok = self._cond.wait_for(lambda: self._seq > seq or self._error, timeout)
            if self._error:
                raise RuntimeError(self._error)
            if not ok:
                raise RuntimeError("Camera không gửi khung hình mới")
            return self._seq, self._frame

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3)
        self._close()


def open_picamera(lock: bool) -> FrameSource:
    cam, _ = start_picamera(fps=FPS, lock=lock)

    def close() -> None:
        cam.stop()
        cam.close()

    return FrameSource(iter_camera(cam), close)


def open_webcam(index: int) -> FrameSource:
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Không mở được webcam {index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    def frames() -> Frames:
        while True:
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError("không đọc được webcam")
            yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    return FrameSource(frames(), cap.release)


def open_folder(folder: Path) -> FrameSource:
    """Phát lặp lại một thư mục khung như camera."""
    def frames() -> Frames:
        while True:
            for frame in iter_folder(folder):
                yield frame
                time.sleep(1 / FPS)

    return FrameSource(frames())


# ----------------------------------------------------------------------------
# Một lượt mở cửa
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Outcome:
    accepted: bool      # True chỉ khi PAD 'real' VÀ nhận ra người đã đăng ký
    title: str
    message: str
    color: str
    detail: str = ""


def judge(decision: Decision, embedder=None, recognizer=None) -> Outcome:
    """Quyết định PAD -> kết quả cuối. Mọi nhánh ngoài 'người đã đăng ký' đều không mở cửa."""
    detail = f"Khung đạt {decision.n_used}/{decision.n_seen}"
    if not np.isnan(decision.score):
        detail += f" | PAD {decision.score:+.3f} (ngưỡng {decision.threshold:+.3f})"
    if decision.label == "retry":
        return Outcome(False, "CHƯA KIỂM TRA ĐƯỢC", decision.hint or "Hãy thử lại.", AMBER, detail)
    if decision.label != "real":
        return Outcome(False, "TỪ CHỐI", "Nghi ngờ khuôn mặt giả mạo.", RED, detail)
    if recognizer is None:
        return Outcome(False, "MẶT THẬT", "Chưa nhận diện: chạy với --users để kiểm tra danh tính.",
                       BLUE, detail)
    who = recognizer.identify(embedder.embed_decision(decision))
    detail += f" | gần nhất {who.candidate}, d² {who.distance:.3f}"
    if who.tau is None:
        return Outcome(False, "TỪ CHỐI", "Chưa chọn ngưỡng người lạ (calibrate).", RED,
                       detail + " (chưa có ngưỡng)")
    detail += f" (ngưỡng {who.tau:.3f})"
    if not who.accepted:
        return Outcome(False, "TỪ CHỐI", "Không nhận ra người dùng.", RED, detail)
    return Outcome(True, "ĐƯỢC PHÉP MỞ CỬA", f"Xin chào {who.name}", GREEN, detail)


class DoorWorker(threading.Thread):
    """Nạp mô hình, mở camera, rồi chờ request() để chạy từng lượt.

    Sự kiện trong self.events: ("ready",), ("progress", đã gom, cần, bbox, lời nhắc),
    ("retry", Outcome, lần, tối đa), ("done", Outcome), ("error", nội dung), ("fatal", nội dung).
    """

    def __init__(self, load_models: Callable[[], tuple], open_source: Callable[[], FrameSource],
                 max_tries: int = 3, retry_pause: float = RETRY_PAUSE) -> None:
        super().__init__(daemon=True)
        self._load_models, self._open_source = load_models, open_source
        self.max_tries, self.retry_pause = max_tries, retry_pause
        self.events: queue.Queue = queue.Queue()
        self.source: Optional[FrameSource] = None
        self._request = threading.Event()
        self._quit = threading.Event()

    def request(self) -> None:
        self._request.set()

    def stop(self) -> None:
        self._quit.set()
        self._request.set()

    def run(self) -> None:
        try:
            pipe, embedder, recognizer = self._load_models()
            if self._quit.is_set():
                return
            self.source = self._open_source()
            pipe.process_frame(self.source.wait_newer(0)[1])  # khởi động MTCNN, bỏ kết quả
            self.events.put(("ready",))
            while True:
                self._request.wait()
                self._request.clear()
                if self._quit.is_set():
                    return
                try:
                    outcome = self._attempt(pipe, embedder, recognizer)
                except Exception as e:  # lỗi giữa lượt: không mở cửa, lượt sau vẫn dùng được
                    self.events.put(("error", str(e)))
                else:
                    if outcome is not None:
                        self.events.put(("done", outcome))
        except (Exception, SystemExit) as e:  # start_picamera báo lỗi bằng SystemExit
            self.events.put(("fatal", str(e)))
        finally:
            if self.source is not None:
                self.source.close()

    def _attempt(self, pipe: PadPipeline, embedder, recognizer) -> Optional[Outcome]:
        for i in range(1, self.max_tries + 1):
            decision = self._collect(pipe)
            if decision is None:
                return None
            outcome = judge(decision, embedder, recognizer)
            if decision.label != "retry" or i == self.max_tries:
                return outcome
            self.events.put(("retry", outcome, i, self.max_tries))
            if self._quit.wait(self.retry_pause):
                return None
        return None

    def _collect(self, pipe: PadPipeline) -> Optional[Decision]:
        pipe.reset()
        seq = self.source.latest()[0]  # chỉ dùng khung chụp sau khi bấm nút
        while not self._quit.is_set():
            seq, frame = self.source.wait_newer(seq)
            decision = pipe.push(frame)
            if decision is not None:
                return decision
            last = pipe.last_result
            self.events.put(("progress", pipe.n_collected, pipe.config.n_good,
                             last.face.bbox if last.face else None, HINTS.get(last.reason)))
        return None


# ----------------------------------------------------------------------------
# Giao diện
# ----------------------------------------------------------------------------
class DoorApp:
    def __init__(self, root: tk.Tk, worker: DoorWorker) -> None:
        self.root, self.worker = root, worker
        self.state = "loading"  # loading | idle | busy | dead
        self._bbox = None
        self._shown_seq = 0
        self._reset_job: Optional[str] = None
        self._closing = False

        root.title("Khoá cửa nhận diện khuôn mặt")
        root.resizable(False, False)
        # Thu nhỏ khung xem trước trên màn hình thấp (ví dụ 800x480).
        self.view_h = max(200, min(480, root.winfo_screenheight() - 300))
        self.view_w = self.view_h * 4 // 3
        self._blank = ImageTk.PhotoImage(Image.new("RGB", (self.view_w, self.view_h), "#202020"))
        self.view = tk.Label(root, image=self._blank, bd=0)
        self.view.pack()
        self.panel = tk.Frame(root)
        self.panel.pack(fill="x")
        self.title = tk.Label(self.panel, font=("TkDefaultFont", 20, "bold"), fg="white")
        self.title.pack(fill="x", pady=(8, 0))
        self.message = tk.Label(self.panel, font=("TkDefaultFont", 13), fg="white",
                                wraplength=self.view_w - 20)
        self.message.pack(fill="x", pady=(0, 8))
        self.detail = tk.Label(root, font=("TkDefaultFont", 9), wraplength=self.view_w - 20)
        self.detail.pack(fill="x", pady=(4, 0))
        self.button = tk.Button(root, text="Mở cửa", font=("TkDefaultFont", 16, "bold"),
                                state="disabled", command=self.start_attempt)
        self.button.pack(fill="x", padx=10, pady=8, ipady=4)
        root.bind("<Return>", lambda _e: self.start_attempt())
        root.protocol("WM_DELETE_WINDOW", self.close)

        self._show("ĐANG KHỞI ĐỘNG", "Đang nạp mô hình và mở camera...", GREY)
        worker.start()
        self._poll_events()
        self._refresh_view()

    def _show(self, title: str, message: str, color: str, detail: str = "") -> None:
        for w in (self.panel, self.title, self.message):
            w.configure(bg=color)
        self.title.configure(text=title)
        self.message.configure(text=message)
        self.detail.configure(text=detail)

    def _idle(self) -> None:
        self._cancel_reset()
        self.state = "idle"
        self.button.configure(state="normal")
        self._show("SẴN SÀNG", "Đứng trước camera rồi bấm Mở cửa.", GREY)

    def _cancel_reset(self) -> None:
        if self._reset_job is not None:
            self.root.after_cancel(self._reset_job)
            self._reset_job = None

    def start_attempt(self) -> None:
        if self.state != "idle":
            return
        self._cancel_reset()
        self.state = "busy"
        self.button.configure(state="disabled")
        self._show("ĐANG KIỂM TRA", "Hãy nhìn thẳng vào camera và giữ yên.", BLUE)
        self.worker.request()

    def _finish(self, title: str, message: str, color: str, detail: str = "") -> None:
        self._bbox = None
        self._show(title, message, color, detail)
        self.state = "idle"  # có thể bấm lượt mới ngay, không cần chờ
        self.button.configure(state="normal")
        self._reset_job = self.root.after(RESULT_SECONDS * 1000, self._idle)

    def _handle(self, event: tuple) -> None:
        kind = event[0]
        if kind == "ready":
            self._idle()
        elif kind == "progress":
            _, good, need, self._bbox, hint = event
            self._show("ĐANG KIỂM TRA", hint or "Hãy giữ yên.", BLUE, f"Khung đạt {good}/{need}")
        elif kind == "retry":
            _, o, i, total = event
            self._bbox = None
            self._show("ĐANG THỬ LẠI", o.message, o.color, f"Lần {i}/{total} | {o.detail}")
        elif kind == "done":
            o = event[1]
            self._finish(o.title, o.message, o.color, o.detail)
        elif kind == "error":
            self._finish("LỖI", event[1], RED)
        elif kind == "fatal":
            self.state = "dead"
            self._bbox = None
            self.button.configure(state="disabled")
            self._show("KHÔNG KHỞI ĐỘNG ĐƯỢC", event[1], RED)

    def _poll_events(self) -> None:
        if self._closing:
            return
        try:
            while True:
                self._handle(self.worker.events.get_nowait())
        except queue.Empty:
            pass
        self.root.after(50, self._poll_events)

    def _refresh_view(self) -> None:
        if self._closing:
            return
        source = self.worker.source
        seq, frame = source.latest() if source is not None else (0, None)
        if frame is not None and seq != self._shown_seq:
            self._shown_seq = seq
            self._photo = ImageTk.PhotoImage(Image.fromarray(self._render(frame)))
            self.view.configure(image=self._photo)
        self.root.after(int(1000 / FPS), self._refresh_view)

    def _render(self, frame: np.ndarray) -> np.ndarray:
        """Vừa khung xem trước (giữ tỉ lệ), vẽ khung mặt, lật gương. Không đụng khung đưa vào PAD."""
        h, w = frame.shape[:2]
        s = min(self.view_w / w, self.view_h / h)
        img = cv2.resize(frame, (max(1, round(w * s)), max(1, round(h * s))))
        if self._bbox is not None:
            x, y, bw, bh = (int(v * s) for v in self._bbox)
            cv2.rectangle(img, (x, y), (x + bw, y + bh), (80, 170, 255), 2)
        canvas = np.full((self.view_h, self.view_w, 3), 32, dtype=np.uint8)
        y0, x0 = (self.view_h - img.shape[0]) // 2, (self.view_w - img.shape[1]) // 2
        canvas[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img[:, ::-1]
        return canvas

    def close(self) -> None:
        self._closing = True
        self.worker.stop()
        self.worker.join(timeout=5)  # để camera được đóng đúng cách
        self.root.destroy()


def load_models(pad_model: Path, users: Optional[Path]) -> tuple:
    from svm_lbp import load_pad

    pipe = PadPipeline(load_pad(pad_model))  # cấu hình mặc định = cấu hình đã chốt trên Pi
    if users is None:
        return pipe, None, None
    from face_embedder import FaceEmbedder
    from face_recognizer import FaceRecognizer

    recognizer = FaceRecognizer.load(users)
    if not recognizer.users:
        raise RuntimeError(f"{users} chưa có người dùng nào")
    embedder = FaceEmbedder()
    embedder.warmup()
    return pipe, embedder, recognizer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--camera", action="store_true", help="Picamera2 (trên Pi)")
    src.add_argument("--webcam", type=int, metavar="N", help="webcam số N (trên PC)")
    src.add_argument("--frames", type=Path, help="phát lại một thư mục khung đầy đủ")
    p.add_argument("--pad-model", type=Path, default=DEFAULT_PAD_MODEL, help="mặc định: %(default)s")
    p.add_argument("--users", type=Path, help="CSDL người dùng .npz (face_recognizer.py)")
    p.add_argument("--max-tries", type=int, default=3, help="số lần tự thử lại khi chưa đủ khung đạt")
    p.add_argument("--no-lock", action="store_true", help="Picamera2: không khoá AE/AWB")
    args = p.parse_args()
    if args.max_tries < 1:
        p.error("--max-tries phải >= 1")
    for path in (args.pad_model, args.users):
        if path is not None and not path.is_file():
            p.error(f"không có file {path}")
    if args.frames is not None and not args.frames.is_dir():
        p.error(f"không có thư mục {args.frames}")

    if args.camera:
        open_source = lambda: open_picamera(lock=not args.no_lock)
    elif args.webcam is not None:
        open_source = lambda: open_webcam(args.webcam)
    else:
        open_source = lambda: open_folder(args.frames)
    worker = DoorWorker(lambda: load_models(args.pad_model, args.users), open_source, args.max_tries)
    root = tk.Tk()
    DoorApp(root, worker)
    root.mainloop()


if __name__ == "__main__":
    main()
