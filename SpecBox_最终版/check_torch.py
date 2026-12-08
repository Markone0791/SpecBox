# -*- coding: utf-8 -*-
"""check_torch.py —— 排查 torch 导入失败（WinError 1114 / DLL 初始化失败）

用法：
    py -3.13 check_torch.py
把输出整段发回来即可。
"""
import os
import sys
import platform
import traceback
import ctypes

print("=" * 60)
print("Python :", sys.version.split()[0], platform.architecture()[0])
print("exe    :", sys.executable)
print()

# 1) CPU 是否支持 AVX2（torch 2.x 的 Windows 轮子要求 AVX2）
try:
    import cpuinfo
    info = cpuinfo.get_cpu_info()
    flags = [f.lower() for f in info.get("flags", [])]
    print("CPU    :", info.get("brand_raw"))
    print("AVX    :", "avx" in flags, "| AVX2:", "avx2" in flags, "| FMA:", "fma" in flags)
    if "avx2" not in flags:
        print(">>> 这颗 CPU 不支持 AVX2，torch 2.x 的官方轮子跑不了")
except Exception as e:
    print("cpuinfo 不可用：", e)
print()

# 2) PATH 里有没有 Anaconda / conda / Intel 的目录（最常见的冲突源）
bad = []
for p in os.environ.get("PATH", "").split(os.pathsep):
    low = p.lower()
    if any(k in low for k in ("anaconda", "miniconda", "conda", "\\tbb", "intel")):
        bad.append(p)
print("可疑 PATH 项：")
if bad:
    for p in bad:
        print("   ", p)
else:
    print("    无")
print()

# 3) VC++ 运行库
for dll in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll"):
    try:
        ctypes.CDLL(dll)
        print(f"{dll:20s} OK")
    except Exception as e:
        print(f"{dll:20s} 缺失 / 加载失败：{e}")
print()

# 4) 真正 import torch
print("-" * 60)
try:
    import torch
    print("torch  :", torch.__version__)
    print("cuda   :", torch.cuda.is_available())
    x = torch.rand(2, 2)
    print("矩阵乘 :", (x @ x).sum().item())
    print(">>> torch 可用")
except Exception as e:
    print("import torch 失败：", type(e).__name__)
    print("   ", e)
    traceback.print_exc()

# 5) torch/lib 目录里的 DLL 有没有丢
try:
    import torch
    lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    files = os.listdir(lib)
    print()
    print("torch/lib：%d 个文件" % len(files))
    for key in ("c10.dll", "torch_cpu.dll", "libiomp5md.dll", "fbgemm.dll"):
        print("   ", key, "有" if key in files else "缺")
except Exception:
    pass

input("\n按回车退出…")