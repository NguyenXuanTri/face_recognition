"""Màn hình trong phòng cho Luồng 2: camera ngoài cửa -> PAD -> nhận diện, tự động.

Hệ thống quan sát camera liên tục; khi có người đứng trước cửa thì tự kiểm tra:
    real  + người đã đăng ký -> ĐƯỢC PHÉP MỞ CỬA
    real  + người lạ         -> từ chối
    spoof                    -> từ chối
    chưa đủ khung đạt        -> tiếp tục thử trong lúc người đó còn đứng trước camera
Sau một kết quả, hệ thống chỉ kiểm tra lại khi người đó rời đi, hoặc sau --hold giây
nếu người đó vẫn đứng đó (ví dụ người dùng bị từ chối nhầm). Không có --users thì chỉ kiểm tra
thật/giả và không bao giờ tự cho phép mở cửa.
Nút "Mở cửa" trên màn hình trong phòng mở cửa cho người quen chưa đăng ký (ghi "thủ công" vào lịch sử);
nút vẫn dùng được khi camera hoặc mô hình gặp lỗi. Mọi lần mở đều đi qua DoorApp.unlock().
unlock() đóng relay của khoá LY-03 qua GPIO17 (--lock-pin) trong --open-seconds giây (door_lock.py).
Không điều khiển được GPIO thì chương trình báo lỗi và dừng, không lặng lẽ chạy mà không có khoá;
chạy thử trên PC (không có GPIO) thì thêm --no-door-lock. Lịch sử chỉ giữ trong bộ nhớ.

Ba luồng: luồng chính vẽ giao diện, FrameSource đọc camera, DoorWorker chạy mô hình.
Chỉ luồng chính được gọi Tkinter; DoorWorker gửi sự kiện qua hàng đợi.

Ví dụ:
    python main.py --camera --users users.npz                    # Pi: Picamera2 + khoá qua GPIO17
    python main.py --webcam 0 --users users.npz --no-door-lock   # PC, để thử giao diện
    python main.py --frames <thư mục khung đầy đủ> --no-door-lock   # phát lại một video đã thu
"""
from __future__ import annotations

import argparse
import queue
import signal
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk

from pipeline import Decision, PadPipeline, iter_camera, iter_folder, start_picamera

DEFAULT_PAD_MODEL = Path("results_pimodel/models/pad_casia_lbp.joblib")
FPS = 15.0
WATCH_FPS = 5.0         # tần suất chạy MTCNN khi chờ người, để Pi không chạy hết công suất cả ngày
ABSENT_SECONDS = 1.5    # không thấy mặt liên tục chừng này giây -> coi là người đã rời đi
MIN_GAP = 3.0           # khoảng cách tối thiểu giữa hai kết quả, chặn thử liên tục
HOLD_SECONDS = 10.0     # người vẫn đứng đó sau kết quả -> kiểm tra lại sau chừng này giây
RESULT_SECONDS = 6      # màn hình giữ kết quả chừng này giây
HISTORY = 12            # số lượt gần nhất hiện trên màn hình
FRAME_TIMEOUT = 5.0     # camera không gửi khung mới quá lâu -> báo lỗi

GREEN, RED, AMBER, BLUE, GREY = "#1b7a3d", "#b3261e", "#8a5a00", "#1f5fc7", "#444444"
Frames = Iterator[np.ndarray]


# ----------------------------------------------------------------------------
# Nguồn khung
# ----------------------------------------------------------------------------
class SourceError(RuntimeError):
    """Camera hoặc nguồn khung không còn dùng được."""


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
                raise SourceError(self._error)
            if not ok:
                raise SourceError("Camera không gửi khung hình mới")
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
    log: str = ""       # một dòng cho lịch sử


def judge(decision: Decision, embedder=None, recognizer=None) -> Outcome:
    """Quyết định PAD -> kết quả cuối. Mọi nhánh ngoài 'người đã đăng ký' đều không mở cửa."""
    detail = f"Khung đạt {decision.n_used}/{decision.n_seen}"
    if not np.isnan(decision.score):
        detail += f" | PAD {decision.score:+.3f} (ngưỡng {decision.threshold:+.3f})"
    if decision.label == "retry":
        return Outcome(False, "ĐANG KIỂM TRA", decision.hint or "Chưa đủ khung đạt.", AMBER, detail)
    if decision.label != "real":
        return Outcome(False, "TỪ CHỐI", "Nghi ngờ khuôn mặt giả mạo.", RED, detail,
                       "TỪ CHỐI  giả mạo")
    if recognizer is None:
        return Outcome(False, "MẶT THẬT", "Chưa nhận diện: chạy với --users để kiểm tra danh tính.",
                       BLUE, detail, "MẶT THẬT  (chưa nhận diện)")
    who = recognizer.identify(embedder.embed_decision(decision))
    detail += f" | gần nhất {who.candidate}, d² {who.distance:.3f}"
    if who.tau is None:
        return Outcome(False, "TỪ CHỐI", "Chưa chọn ngưỡng người lạ (calibrate).", RED,
                       detail + " (chưa có ngưỡng)", "TỪ CHỐI  chưa có ngưỡng người lạ")
    detail += f" (ngưỡng {who.tau:.3f})"
    if not who.accepted:
        return Outcome(False, "TỪ CHỐI", "Người lạ: không khớp người dùng nào.", RED, detail,
                       f"TỪ CHỐI  người lạ (gần {who.candidate}, d² {who.distance:.2f})")
    return Outcome(True, "ĐƯỢC PHÉP MỞ CỬA", who.name, GREEN, detail,
                   f"MỞ CỬA  {who.name} (d² {who.distance:.2f})")


class DoorWorker(threading.Thread):
    """Nạp mô hình, mở camera, rồi tự kiểm tra mỗi khi có người trước camera.

    Sự kiện trong self.events:
        ("ready",), ("watch", bbox|None), ("progress", đã gom, cần, bbox, lời nhắc),
        ("hint", lời nhắc), ("done", Outcome), ("left",), ("error", nội dung), ("fatal", nội dung).
    """

    def __init__(self, load_models: Callable[[], tuple], open_source: Callable[[], FrameSource],
                 watch_fps: float = WATCH_FPS, absent_seconds: float = ABSENT_SECONDS,
                 min_gap: float = MIN_GAP, hold: float = HOLD_SECONDS) -> None:
        super().__init__(daemon=True)
        self._load_models, self._open_source = load_models, open_source
        self.watch_period = 1.0 / watch_fps
        self.absent_seconds, self.min_gap, self.hold = absent_seconds, min_gap, hold
        self.events: queue.Queue = queue.Queue()
        self.source: Optional[FrameSource] = None
        self._quit = threading.Event()

    def stop(self) -> None:
        self._quit.set()

    def run(self) -> None:
        try:
            pipe, embedder, recognizer = self._load_models()
            if self._quit.is_set():
                return
            self.source = self._open_source()
            self.events.put(("ready",))
            self._loop(pipe, embedder, recognizer)
        except (Exception, SystemExit) as e:  # start_picamera báo lỗi bằng SystemExit
            self.events.put(("fatal", str(e)))
        finally:
            if self.source is not None:
                self.source.close()

    def _loop(self, pipe: PadPipeline, embedder, recognizer) -> None:
        seq = 0
        last_seen = 0.0          # lần cuối thấy mặt khi đang chờ người rời đi
        result_at = None         # thời điểm có kết quả gần nhất; None = đang chờ người mới
        last_check = 0.0
        while not self._quit.is_set():
            # Chờ người: chỉ chạy MTCNN WATCH_FPS lần mỗi giây.
            if self._quit.wait(max(0.0, last_check + self.watch_period - time.monotonic())):
                return
            seq, frame = self.source.wait_newer(seq)
            last_check = now = time.monotonic()
            face = pipe.detector.detect_largest(frame)
            self.events.put(("watch", face.bbox if face else None))
            if result_at is not None:  # vừa có kết quả: chờ người rời đi hoặc hết thời gian giữ
                if face is None:
                    if now - last_seen >= self.absent_seconds and now - result_at >= self.min_gap:
                        result_at = None
                        self.events.put(("left",))
                    continue
                last_seen = now
                if now - result_at < self.hold:
                    continue
                result_at = None  # vẫn đứng đó sau thời gian giữ: kiểm tra lại
            if face is None:
                continue
            try:
                seq, decision = self._collect(pipe, seq)
                if decision is None:
                    return
                outcome = judge(decision, embedder, recognizer)
            except SourceError:
                raise  # camera hỏng: không thử tiếp
            except Exception as e:  # lỗi trong một lượt: không mở cửa, lượt sau vẫn chạy
                self.events.put(("error", str(e)))
                result_at = last_seen = time.monotonic()
                continue
            if decision.label == "retry":  # chưa kết luận: không ghi lịch sử, thử tiếp nếu người còn đó
                if decision.reason != "no_face":
                    self.events.put(("hint", outcome.message))
                continue
            self.events.put(("done", outcome))
            result_at = last_seen = time.monotonic()

    def _collect(self, pipe: PadPipeline, seq: int) -> Tuple[int, Optional[Decision]]:
        pipe.reset()  # chỉ dùng các khung chụp sau khi thấy mặt
        while not self._quit.is_set():
            seq, frame = self.source.wait_newer(seq)
            decision = pipe.push(frame)
            if decision is not None:
                return seq, decision
            last = pipe.last_result
            self.events.put(("progress", pipe.n_collected, pipe.config.n_good,
                             last.face.bbox if last.face else None, None))
        return seq, None


# ----------------------------------------------------------------------------
# Giao diện
# ----------------------------------------------------------------------------
class DoorApp:
    def __init__(self, root: tk.Tk, worker: DoorWorker, door=None) -> None:
        """door: DoorLock (door_lock.py) hoặc None = chưa nối khoá, chỉ hiện kết quả."""
        self.root, self.worker, self.door = root, worker, door
        self.state = "loading"  # loading | watch | busy | result | dead
        self._bbox = None
        self._shown_seq = 0
        self._reset_job: Optional[str] = None
        self._closing = False
        self._fatal: Optional[str] = None  # camera/mô hình đã dừng: nút mở cửa vẫn dùng được

        root.title("Khoá cửa: màn hình trong phòng")
        root.resizable(False, False)
        # Thu nhỏ khung xem trước trên màn hình thấp (ví dụ 800x480).
        self.view_h = max(200, min(480, root.winfo_screenheight() - 330))
        self.view_w = self.view_h * 4 // 3
        self._blank = ImageTk.PhotoImage(Image.new("RGB", (self.view_w, self.view_h), "#202020"))
        top = tk.Frame(root)
        top.pack()
        self.view = tk.Label(top, image=self._blank, bd=0)
        self.view.pack(side="left")
        side = tk.Frame(top, width=300)
        side.pack(side="left", fill="y", padx=8)
        tk.Label(side, text="Lịch sử", font=("TkDefaultFont", 12, "bold"), anchor="w").pack(fill="x")
        self.history = tk.Listbox(side, width=40, font=("TkDefaultFont", 10), activestyle="none")
        self.history.pack(fill="both", expand=True, pady=(2, 0))
        self.open_button = tk.Button(side, text="Mở cửa", font=("TkDefaultFont", 16, "bold"),
                                     bg=GREEN, fg="white", activebackground=GREEN,
                                     activeforeground="white", command=self.manual_unlock)
        self.open_button.pack(fill="x", pady=(8, 0), ipady=6)
        self.panel = tk.Frame(root)
        self.panel.pack(fill="x")
        self.title = tk.Label(self.panel, font=("TkDefaultFont", 20, "bold"), fg="white")
        self.title.pack(fill="x", pady=(8, 0))
        self.message = tk.Label(self.panel, font=("TkDefaultFont", 13), fg="white", wraplength=900)
        self.message.pack(fill="x", pady=(0, 8))
        self.detail = tk.Label(root, font=("TkDefaultFont", 9), wraplength=900)
        self.detail.pack(fill="x", pady=4)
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

    def _watch(self) -> None:
        self._reset_job = None
        if self._fatal is not None:  # hết thời gian hiện kết quả: quay lại báo lỗi, không giả vờ đang theo dõi
            self.state = "dead"
            self._show("KHÔNG CHẠY ĐƯỢC", f"{self._fatal}\nVẫn mở cửa được bằng nút.", RED)
            return
        self.state = "watch"
        self._show("ĐANG THEO DÕI", "Chưa có ai trước cửa.", GREY)

    def _add_history(self, text: str, color: str) -> None:
        self.history.insert(0, f"{time.strftime('%H:%M:%S')}  {text}")
        self.history.itemconfig(0, fg=color)
        if self.history.size() > HISTORY:
            self.history.delete(HISTORY, "end")

    def unlock(self, who: str) -> Optional[str]:
        """Điểm duy nhất mở cửa (tự động hoặc bằng nút). Trả về None nếu mở được, ngược lại là lý do lỗi."""
        if self.door is None:
            return None  # chưa nối khoá: chỉ hiện kết quả
        try:
            self.door.unlock()
        except Exception as e:  # khoá đang nghỉ, lỗi GPIO...: cửa vẫn khoá
            return str(e)
        return None

    def _lock_failed(self, who: str, error: str) -> None:
        self._add_history(f"LỖI KHOÁ  {who}: {error}", RED)
        self._result("KHÔNG MỞ ĐƯỢC KHOÁ", error, RED, f"Yêu cầu mở cho: {who}")

    def _lock_note(self) -> str:
        if self.door is None:
            return "Không điều khiển khoá (chạy với --no-door-lock)."
        return f"Khoá mở {self.door.open_seconds:g} giây."

    def manual_unlock(self) -> None:
        if self._closing:
            return
        error = self.unlock("thủ công")
        if error is not None:
            self._lock_failed("thủ công", error)
            return
        self._add_history("MỞ CỬA  thủ công (nút trong phòng)", GREEN)
        self._result("ĐÃ MỞ CỬA", "Mở thủ công bằng nút trong phòng.", GREEN, self._lock_note())

    def _result(self, title: str, message: str, color: str, detail: str = "") -> None:
        if self._reset_job is not None:
            self.root.after_cancel(self._reset_job)
        self.state = "result"
        self._show(title, message, color, detail)
        self._reset_job = self.root.after(RESULT_SECONDS * 1000, self._watch)

    def _handle(self, event: tuple) -> None:
        kind = event[0]
        if kind == "ready":
            self._watch()
        elif kind == "watch":
            self._bbox = event[1]
            if self.state == "busy" and event[1] is None:  # người đã đi trước khi có kết luận
                self._watch()
        elif kind == "progress":
            _, good, need, self._bbox, _ = event
            if self.state != "result":
                self.state = "busy"
                self._show("ĐANG KIỂM TRA", "Có người trước cửa.", BLUE, f"Khung đạt {good}/{need}")
        elif kind == "hint":
            if self.state != "result":
                self._show("ĐANG KIỂM TRA", f"Chưa kết luận được: {event[1]}", AMBER)
        elif kind == "done":
            o = event[1]
            if o.accepted:
                error = self.unlock(o.message)  # o.message là tên người dùng
                if error is not None:
                    self._lock_failed(o.message, error)
                    return
                self._add_history(o.log or o.title, o.color)
                self._result(o.title, o.message, o.color, f"{self._lock_note()} | {o.detail}")
                return
            self._add_history(o.log or o.title, o.color)
            self._result(o.title, o.message, o.color, o.detail)
        elif kind == "left":
            pass  # màn hình tự trở về sau RESULT_SECONDS
        elif kind == "error":
            self._add_history(f"LỖI  {event[1]}", RED)
            self._result("LỖI", event[1], RED)
        elif kind == "fatal":
            self._fatal = event[1]
            self._bbox = None
            self._add_history(f"DỪNG  {event[1]}", RED)
            if self.state != "result":
                self._watch()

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
        """Vừa khung xem trước (giữ tỉ lệ) và vẽ khung mặt. Không đụng khung đưa vào PAD.

        Không lật gương: màn hình ở trong phòng, người xem không phải người đứng trước camera.
        """
        h, w = frame.shape[:2]
        s = min(self.view_w / w, self.view_h / h)
        img = cv2.resize(frame, (max(1, round(w * s)), max(1, round(h * s))))
        if self._bbox is not None:
            x, y, bw, bh = (int(v * s) for v in self._bbox)
            cv2.rectangle(img, (x, y), (x + bw, y + bh), (80, 170, 255), 2)
        canvas = np.full((self.view_h, self.view_w, 3), 32, dtype=np.uint8)
        y0, x0 = (self.view_h - img.shape[0]) // 2, (self.view_w - img.shape[1]) // 2
        canvas[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
        return canvas

    def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        try:
            if self.door is not None:
                self.door.close()  # ngắt relay trước tiên: cửa phải khoá khi chương trình dừng
        finally:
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
    p.add_argument("--hold", type=float, default=HOLD_SECONDS,
                   help="người vẫn đứng trước camera sau kết quả: kiểm tra lại sau chừng này giây")
    p.add_argument("--no-lock", action="store_true", help="Picamera2: không khoá AE/AWB")
    p.add_argument("--lock-pin", type=int, default=17, metavar="GPIO",
                   help="GPIO (BCM) nối IN của relay (mặc định %(default)s = chân vật lý 11)")
    p.add_argument("--no-door-lock", action="store_true",
                   help="không điều khiển khoá, chỉ hiện kết quả (chạy thử trên PC)")
    p.add_argument("--open-seconds", type=float, default=3.0, help="thời gian giữ khoá mở (tối đa 10)")
    p.add_argument("--relay-active-low", action="store_true", help="module relay kích mức thấp")
    args = p.parse_args()
    if args.hold < MIN_GAP:
        p.error(f"--hold phải >= {MIN_GAP}")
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
    worker = DoorWorker(lambda: load_models(args.pad_model, args.users), open_source, hold=args.hold)
    door = None
    if not args.no_door_lock:
        try:
            from door_lock import MAX_SECONDS, DoorLock
        except ImportError as e:
            p.error(f"thiếu door_lock.py cạnh main.py ({e})")
        if not 0 < args.open_seconds <= MAX_SECONDS:
            p.error(f"--open-seconds phải trong (0, {MAX_SECONDS:g}]")
        try:
            door = DoorLock(args.lock_pin, active_high=not args.relay_active_low,
                            open_seconds=args.open_seconds)  # relay nhả ngay khi nhận chân GPIO
        except ImportError:
            p.error("không có thư viện gpiozero: trên Pi chạy 'sudo apt install python3-gpiozero "
                    "python3-lgpio'; trên PC thêm --no-door-lock")
        except Exception as e:  # không phải Pi, chân GPIO đang bị chương trình khác giữ...
            p.error(f"không điều khiển được GPIO{args.lock_pin}: {e}. "
                    "Kiểm tra lại chân, hoặc thêm --no-door-lock để chạy không có khoá")
    try:
        root = tk.Tk()
        app = DoorApp(root, worker, door)
        # Ctrl+C hoặc hệ thống tắt chương trình: đóng đúng cách để relay được ngắt.
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: root.after(0, app.close))
        root.mainloop()
    finally:
        if door is not None:
            door.close()


if __name__ == "__main__":
    main()
