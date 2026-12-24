"""Điều khiển khoá chốt điện từ LY-03 (12 V, thường đóng) qua module relay 5 V 1 kênh.

Đấu dây (mục 3.7): GPIO17 (chân 11) -> IN, 5 V (chân 2) -> VCC, GND (chân 6) -> GND;
+12 V -> COM, NO -> cực dương khoá, cực âm khoá -> cực âm 12 V; 1N4007 song song cuộn dây khoá.
GPIO mức cao -> relay đóng COM-NO -> khoá có điện -> chốt thụt vào -> cửa mở.
Mất điện, chương trình dừng hoặc Pi khởi động lại -> relay nhả -> cửa khoá.

An toàn cho cuộn dây (nhà bán khuyến cáo mỗi lần kích không quá khoảng 10 giây):
- Mỗi lần mở chỉ đóng relay open_seconds giây (mặc định 3) rồi tự ngắt.
- Mở tiếp khi đang mở thì gia hạn, nhưng tổng thời gian đóng liên tục không quá max_seconds (10).
- Sau mỗi lần ngắt, cuộn dây được nghỉ ít nhất rest_seconds (1) trước khi được mở lại.
- close() luôn ngắt relay; gọi khi thoát chương trình.
Chương trình bị tắt đột ngột (kill -9, treo) khi relay đang đóng thì phần mềm không ngắt được:
đó là giới hạn của điều khiển bằng phần mềm.

Thử dây nối trên Pi (venv env2; relay đóng 2 giây rồi nhả):
    python door_lock.py --pin 17 --seconds 2
    python door_lock.py --pin 17 --seconds 2 --active-low    # module relay kích mức thấp
"""
from __future__ import annotations

import argparse
import threading
import time
from typing import Optional

DEFAULT_PIN = 17           # BCM GPIO17 = chân vật lý 11
OPEN_SECONDS = 3.0
MAX_SECONDS = 10.0
REST_SECONDS = 1.0


class LockBusy(RuntimeError):
    """Cuộn dây khoá đang nghỉ sau lần kích trước; thử lại sau ít giây."""


class DoorLock:
    def __init__(self, pin: int = DEFAULT_PIN, active_high: bool = True,
                 open_seconds: float = OPEN_SECONDS, max_seconds: float = MAX_SECONDS,
                 rest_seconds: float = REST_SECONDS, device=None) -> None:
        """device: đối tượng có on()/off()/close() (để thử); None = gpiozero.OutputDevice."""
        if not 0 < open_seconds <= max_seconds <= MAX_SECONDS:
            raise ValueError(f"cần 0 < open_seconds <= max_seconds <= {MAX_SECONDS}")
        if rest_seconds < 0:
            raise ValueError("rest_seconds phải >= 0")
        if device is None:
            from gpiozero import OutputDevice  # có sẵn trên Raspberry Pi OS; import trễ để chạy được trên PC

            # initial_value=False: relay nhả ngay khi chương trình nhận chân GPIO.
            device = OutputDevice(pin, active_high=active_high, initial_value=False)
        self._dev = device
        self.open_seconds, self.max_seconds, self.rest_seconds = open_seconds, max_seconds, rest_seconds
        self._mutex = threading.Lock()
        self._timer: Optional[threading.Timer] = None
        self._token = 0                    # mỗi lần hẹn giờ ngắt có một mã; mã cũ thì bỏ qua
        self._opened_at: Optional[float] = None
        self._closed_at = float("-inf")
        self._shut = False

    @property
    def is_open(self) -> bool:
        return self._opened_at is not None

    def unlock(self, seconds: Optional[float] = None) -> float:
        """Đóng relay (mở cửa) rồi tự ngắt sau `seconds` giây. Trả về số giây cửa còn mở.

        Không chặn luồng gọi: việc ngắt do một bộ hẹn giờ làm.
        """
        seconds = self.open_seconds if seconds is None else float(seconds)
        if not 0 < seconds <= self.max_seconds:
            raise ValueError(f"seconds phải trong (0, {self.max_seconds}]")
        with self._mutex:
            if self._shut:
                raise RuntimeError("khoá đã đóng (chương trình đang thoát)")
            now = time.monotonic()
            if self._opened_at is None:
                wait = self._closed_at + self.rest_seconds - now
                if wait > 0:
                    raise LockBusy(f"khoá đang nghỉ, thử lại sau {wait:.1f} giây")
                self._dev.on()
                self._opened_at = now
            end = min(now + seconds, self._opened_at + self.max_seconds)
            self._schedule_off(end - now)
            return end - now

    def lock(self) -> None:
        """Ngắt relay ngay (cửa khoá)."""
        with self._mutex:
            self._off()

    def close(self) -> None:
        """Ngắt relay và trả chân GPIO. Gọi nhiều lần không sao."""
        with self._mutex:
            if self._shut:
                return
            self._shut = True
            try:
                self._off()
            finally:
                self._dev.close()

    # ---- nội bộ (gọi khi đang giữ self._mutex) ----
    def _schedule_off(self, delay: float) -> None:
        if self._timer is not None:
            self._timer.cancel()
        self._token += 1
        self._timer = threading.Timer(max(0.0, delay), self._expire, args=(self._token,))
        self._timer.daemon = True
        self._timer.start()

    def _expire(self, token: int) -> None:
        with self._mutex:
            if token == self._token:  # bộ hẹn giờ cũ đã bị thay bằng lần gia hạn sau thì bỏ qua
                self._off()

    def _off(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self._token += 1
        was_open = self._opened_at is not None
        self._dev.off()  # luôn ngắt, kể cả khi tưởng đã ngắt
        if was_open:
            self._opened_at = None
            self._closed_at = time.monotonic()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pin", type=int, default=DEFAULT_PIN, help="số GPIO theo BCM (mặc định %(default)s = chân 11)")
    p.add_argument("--seconds", type=float, default=2.0, help="thời gian đóng relay")
    p.add_argument("--active-low", action="store_true", help="module relay kích mức thấp")
    args = p.parse_args()
    lock = DoorLock(args.pin, active_high=not args.active_low)
    try:
        held = lock.unlock(args.seconds)
        print(f"Relay đóng (cửa mở) trong {held:.1f} giây trên GPIO{args.pin}...", flush=True)
        while lock.is_open:
            time.sleep(0.05)
        print("Relay đã nhả (cửa khoá).")
    finally:
        lock.close()


if __name__ == "__main__":
    main()
