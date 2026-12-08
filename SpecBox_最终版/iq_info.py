# -*- coding: utf-8 -*-
"""
iq_info.py —— 原始 IQ 文件的采样点 / 采样时间速查

用法：
    python iq_info.py data.cf32 --fs 20e6
    python iq_info.py data.cf32 --fs 20e6 --at 12345
    python iq_info.py data.cf32 --fs 20e6 --stft 1024 256

参数：
    --fs      采样率（Hz，可写 20e6 / 20M / 20000000）
    --fmt     样本格式，默认 cf32；见下表
    --at K    查看第 K 个复数样本的时间和 I/Q 值
    --head N  打印前 N 个样本（默认不打印）
    --stft NFFT HOP   额外输出 STFT 的帧时间与频率分辨率
    --offset  数据在文件中的字节偏移（有些文件带文件头）

格式与每样本字节数：
    cf32  complex float32  I,Q 各 4 字节   8 字节/样本   （最常见，GNU Radio / SigMF）
    cf64  complex float64  I,Q 各 8 字节  16 字节/样本
    ci16  complex int16    I,Q 各 2 字节   4 字节/样本   （USRP 原始、sc16）
    ci8   complex int8     I,Q 各 1 字节   2 字节/样本   （bladeRF sc8、部分采集卡）
"""

import os
import sys
import argparse

import numpy as np

# 控制台编码兜底：个别字符（如 µ）在 GBK 控制台会抛 UnicodeEncodeError
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(errors="replace")
    except Exception:
        pass

FORMATS = {
    "cf32": (8, np.complex64),
    "cf64": (16, np.complex128),
    "ci16": (4, np.dtype([("i", "<i2"), ("q", "<i2")])),
    "ci8": (2, np.dtype([("i", "i1"), ("q", "i1")])),
}


def parse_rate(s):
    s = str(s).strip().lower().replace("_", "")
    mult = 1.0
    if s.endswith("k"):
        mult, s = 1e3, s[:-1]
    elif s.endswith("m"):
        mult, s = 1e6, s[:-1]
    elif s.endswith("g"):
        mult, s = 1e9, s[:-1]
    return float(s) * mult


def fmt_time(t):
    """把秒数格式化成人能读的形式。"""
    if t == 0:
        return "0 s"
    if t >= 1:
        return f"{t:.6f} s"
    if t >= 1e-3:
        return f"{t * 1e3:.6f} ms"
    if t >= 1e-6:
        return f"{t * 1e6:.6f} us"
    return f"{t * 1e9:.3f} ns"


def read_samples(path, fmt, k, count, offset=0):
    bps, dt = FORMATS[fmt]
    with open(path, "rb") as f:
        f.seek(offset + k * bps)
        raw = f.read(count * bps)
    if fmt in ("cf32", "cf64"):
        return np.frombuffer(raw, dtype=dt).astype(np.complex128)
    arr = np.frombuffer(raw, dtype=dt)
    return arr["i"].astype(np.float64) + 1j * arr["q"].astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--fs", required=True, help="采样率，如 20e6")
    ap.add_argument("--fmt", default="cf32", choices=sorted(FORMATS))
    ap.add_argument("--offset", type=int, default=0, help="文件头字节数")
    ap.add_argument("--at", type=int, default=None, help="查看第 K 个样本")
    ap.add_argument("--head", type=int, default=0, help="打印前 N 个样本")
    ap.add_argument("--stft", nargs=2, type=int, metavar=("NFFT", "HOP"))
    args = ap.parse_args()

    fs = parse_rate(args.fs)
    bps, _dt = FORMATS[args.fmt]

    size = os.path.getsize(args.path)
    payload = size - args.offset
    if payload <= 0:
        print("文件比 offset 还小，检查 --offset")
        return 1

    n = payload // bps
    rem = payload % bps
    T = n / fs
    dt = 1.0 / fs

    print(f"文件      : {args.path}")
    print(f"大小      : {size:,} 字节")
    if args.offset:
        print(f"偏移      : {args.offset} 字节")
    print(f"格式      : {args.fmt}（{bps} 字节/复数样本）")
    print(f"采样率    : {fs:,.0f} Hz")
    print(f"样本数 N  : {n:,} 个复数样本 = {2 * n:,} 个实数（I、Q 各 {n:,}）")
    print(f"采样间隔  : {fmt_time(dt)}")
    print(f"总时长    : {fmt_time(T)}")
    print(f"起的样本  : k=0            → t=0")
    if n > 0:
        print(f"止的样本  : k={n - 1:,}     → t={fmt_time((n - 1) / fs)}（不含最后一刻）")
    if rem:
        print(f"[!] 剩余 {rem} 字节凑不满一个样本，格式可能不是 {args.fmt}")

    if args.at is not None:
        k = args.at
        if not (0 <= k < n):
            print(f"\n--at {k} 越界（有效范围 0 ~ {n - 1:,}）")
        else:
            v = read_samples(args.path, args.fmt, k, 1, args.offset)[0]
            print(f"\n第 {k:,} 个样本：t = {fmt_time(k / fs)}")
            print(f"  I = {v.real:.6f}   Q = {v.imag:.6f}   |x| = {abs(v):.6f}   "
                  f"相位 = {np.angle(v):.6f} rad")

    if args.head:
        m = min(args.head, n)
        vals = read_samples(args.path, args.fmt, 0, m, args.offset)
        print(f"\n前 {m} 个样本：")
        print("  k            t              I            Q")
        for k in range(m):
            print(f"  {k:<10d} {fmt_time(k / fs):>12}  {vals[k].real:>12.6f} {vals[k].imag:>12.6f}")

    if args.stft:
        nfft, hop = args.stft
        frames = 1 + (n - nfft) // hop if n >= nfft else 0
        print(f"\nSTFT（NFFT={nfft}, HOP={hop}）")
        print(f"  帧数        : {frames:,}")
        print(f"  帧移        : {fmt_time(hop / fs)}（相邻两帧的时间差）")
        print(f"  帧长        : {fmt_time(nfft / fs)}")
        print(f"  时间分辨率  : {fmt_time(hop / fs)}")
        print(f"  频率分辨率  : {fs / nfft:,.2f} Hz")
        print(f"  帧 i 的中心 : t = (i*{hop} + {nfft // 2}) / fs")
        if frames:
            print(f"  首帧中心    : t = {fmt_time((nfft // 2) / fs)}")
            print(f"  末帧中心    : t = {fmt_time(((frames - 1) * hop + nfft // 2) / fs)}")
        print(f"  频点 k      : f = k * fs/{nfft}"
              f" = k * {fs / nfft:,.2f} Hz（单边 0~{fs / 2:,.0f} Hz）")
        print(f"  像素 (col,row) → t = (col*{hop} + {nfft // 2})/fs, "
              f"f = row * {fs / nfft:,.2f} Hz")

    return 0


if __name__ == "__main__":
    sys.exit(main())