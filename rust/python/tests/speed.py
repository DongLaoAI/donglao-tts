"""Prints the speed of the installed package on this machine:  python tests/speed.py [threads]"""

import platform
import sys
import time

import numpy as np
from donglaotts_rs import SAMPLE_RATE, RustTTS

TEXTS = [
    "Cảm ơn quý khách đã gọi đến, xin vui lòng giữ máy trong giây lát.",
    "Hôm nay trời nắng đẹp, nhiệt độ cao nhất khoảng ba mươi hai độ.",
    "Đơn hàng của bạn đã được giao cho đơn vị vận chuyển vào sáng nay.",
    "Tiếng Việt có sáu thanh điệu, và mỗi thanh làm thay đổi nghĩa của từ.",
]
threads = int(sys.argv[1]) if len(sys.argv) > 1 else None
for precision in ("q8_0", "f16"):
    tts = RustTTS.from_pretrained(precision=precision, threads=threads)
    list(tts.stream(TEXTS[0], seed=0))
    first, samples, start = [], 0, time.perf_counter()
    for text in TEXTS:
        began = time.perf_counter()
        for i, piece in enumerate(tts.stream(text, seed=1)):
            if i == 0:
                first.append(time.perf_counter() - began)
            samples += len(piece)
    alone = samples / SAMPLE_RATE / (time.perf_counter() - start)
    start = time.perf_counter()
    seconds = sum(s.duration for s in tts.synthesize_batch(TEXTS * 2, seed=1))
    together = seconds / (time.perf_counter() - start)
    print(
        f"{platform.system()} {platform.machine()} {precision}: {alone:.1f}x real time one by one, "
        f"{together:.1f}x in batches of 8, first audio after {1000 * np.median(first):.0f} ms"
    )
