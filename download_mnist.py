# -*- coding: utf-8 -*-
"""
MNIST 数据集断点续传下载脚本

背景:
    国内直连 yann.lecun.com 会 502，torchvision 的下载器又不读系统代理。
    走代理虽能连上，但传输中途常被掐断（SSL_ERROR_SYSCALL / Connection reset），
    导致文件只下载一部分。

本脚本的特点:
    1. 走本地代理 (默认 127.0.0.1:7897)
    2. 断点续传: 断了就从断点继续，不用从头下
    3. 自动重试: 默认最多重试 30 次
    4. MD5 校验: 保证文件完整

用法:
    python download_mnist.py
    python download_mnist.py --tool curl
    set MNIST_PROXY=http://127.0.0.1:7890 && python download_mnist.py
"""

import argparse
import hashlib
import os
import subprocess
import sys
import time
import urllib.request

DEFAULT_PROXY = os.environ.get("MNIST_PROXY", "http://127.0.0.1:7897")
RAW_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "MNIST", "raw")

FILES = [
    # (文件名, .gz 的 MD5, 解压后文件的 MD5)
    ("train-images-idx3-ubyte.gz",
     "f68b3c2dcbeaaa9fbdd348bbdeb94873",
     "6bbc9ace898e44ae57da46a324031adb"),
    ("train-labels-idx1-ubyte.gz",
     "d53e105ee54ea40749a09fcbcd1e9432",
     "a25bea736e30d166cdddb491f175f624"),
    ("t10k-images-idx3-ubyte.gz",
     "9fb629c4189551a2d022fa330f9573f3",
     "2646ac647ad5339dbf082846283269ea"),
    ("t10k-labels-idx1-ubyte.gz",
     "ec29112dd5afa0611ce80d1b7f02629c",
     "27ae3e4e09519cfbb04c329615203637"),
]

MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
]


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def human(n):
    return "%.2f MB" % (n / 1048576.0)


# ------------------------------------------------------------------
# 下载器 1: curl (推荐，续传最可靠)
# ------------------------------------------------------------------
def fetch_curl(url, tmp, proxy, retries):
    for attempt in range(1, retries + 1):
        cmd = [
            "curl.exe",
            "-L",                     # 跟随重定向
            "--fail",                 # HTTP 错误码视为失败
            "--connect-timeout", "20",
            "--speed-time", "60",     # 60 秒内平均速度低于阈值则中断
            "--speed-limit", "1024",  # 低于 1KB/s 视为卡死
            "-C", "-",                # 断点续传，关键
            "-o", tmp,
        ]
        if proxy:
            cmd += ["-x", proxy]
        else:
            cmd += ["--noproxy", "*"]
        cmd.append(url)

        before = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        print("       第 %d/%d 次尝试 (已有 %s)" % (attempt, retries, human(before)))
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        after = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        print("       本次新增 %s，当前 %s" % (human(max(0, after - before)), human(after)))

        if r.returncode == 0:
            return True
        time.sleep(2)
    return False


# ------------------------------------------------------------------
# 下载器 2: urllib (纯 Python，支持 Range 续传)
# ------------------------------------------------------------------
def fetch_urllib(url, tmp, proxy, retries):
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": proxy, "https": proxy} if proxy
                                    else {})
    )
    for attempt in range(1, retries + 1):
        have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        req = urllib.request.Request(url)
        # 告诉服务器从断点开始传
        if have > 0:
            req.add_header("Range", "bytes=%d-" % have)
        print("       第 %d/%d 次尝试 (已有 %s)" % (attempt, retries, human(have)))

        try:
            with opener.open(req, timeout=30) as resp:
                # 服务器不支持 Range 时返回 200，只能从头写
                mode = "ab" if resp.status == 206 else "wb"
                if mode == "wb":
                    have = 0
                total = int(resp.headers.get("Content-Length") or 0) + have
                got = have
                with open(tmp, mode) as out:
                    while True:
                        chunk = resp.read(256 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        got += len(chunk)
                        if total:
                            sys.stdout.write("\r             %5.1f%%  %s / %s"
                                             % (got * 100.0 / total, human(got), human(total)))
                            sys.stdout.flush()
                print()
                # 读完了：Content-Length 对得上就算成功
                if total and got >= total:
                    return True
        except Exception as e:
            print("       中断: %s" % e)
            if os.path.exists(tmp):
                print("       当前已下载 %s，下次从断点继续" % human(os.path.getsize(tmp)))
        time.sleep(2)
    return False


def extract_one(filename, expected_md5):
    """把 .gz 解压成 torchvision 需要的无后缀文件，并校验 MD5"""
    import gzip

    src = os.path.join(RAW_DIR, filename)
    dst = os.path.join(RAW_DIR, os.path.splitext(filename)[0])  # 去掉 .gz

    if os.path.exists(dst):
        if md5_of(dst) == expected_md5:
            print("[跳过] %s 已解压且完整" % os.path.basename(dst))
            return True
        print("[修复] %s 已存在但 MD5 不符，重新解压" % os.path.basename(dst))
        os.remove(dst)

    print("[解压] %s -> %s" % (filename, os.path.basename(dst)))
    tmp = dst + ".part"
    try:
        with gzip.open(src, "rb") as fin, open(tmp, "wb") as fout:
            for chunk in iter(lambda: fin.read(1024 * 1024), b""):
                fout.write(chunk)
    except Exception as e:
        print("       解压失败: %s（源文件可能损坏，删除后重跑本脚本）" % e)
        if os.path.exists(tmp):
            os.remove(tmp)
        return False

    got = md5_of(tmp)
    if got != expected_md5:
        print("       MD5 不符 (得到 %s)，重新解压" % got)
        os.remove(tmp)
        return False

    os.replace(tmp, dst)
    print("       完成，MD5 校验通过 (%s)" % human(os.path.getsize(dst)))
    return True


def download_one(filename, gz_md5, raw_md5, proxy, tool, retries):
    dst = os.path.join(RAW_DIR, filename)
    tmp = dst + ".part"

    if os.path.exists(dst):
        if md5_of(dst) == gz_md5:
            print("[跳过] %s 已存在且完整 (%s)" % (filename, human(os.path.getsize(dst))))
            return True
        print("[修复] %s 已存在但 MD5 不符，删除重下" % filename)
        os.remove(dst)

    fetch = fetch_curl if tool == "curl" else fetch_urllib

    for base in MIRRORS:
        url = base + filename
        print("[下载] %s" % url)
        if not fetch(url, tmp, proxy, retries):
            if os.path.exists(tmp):
                print("       该源失败，保留 %s 断点" % human(os.path.getsize(tmp)))
            print("       换下一个源")
            continue

        got = md5_of(tmp)
        if got != gz_md5:
            print("       MD5 不符 (得到 %s)，删除后换源" % got)
            os.remove(tmp)
            continue

        os.replace(tmp, dst)
        print("       完成，MD5 校验通过 (%s)" % human(os.path.getsize(dst)))
        return True

    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", choices=["curl", "urllib"], default="curl")
    ap.add_argument("--proxy", default=DEFAULT_PROXY)
    ap.add_argument("--retries", type=int, default=30)
    args = ap.parse_args()

    os.makedirs(RAW_DIR, exist_ok=True)
    print("保存目录 : %s" % RAW_DIR)
    print("下载工具 : %s" % args.tool)
    print("代理     : %s" % (args.proxy or "(不使用)"))
    print("最大重试 : %d 次/文件" % args.retries)
    print()

    for filename, gz_md5, raw_md5 in FILES:
        if not download_one(filename, gz_md5, raw_md5, args.proxy, args.tool, args.retries):
            print("\n[失败] %s 无法下载" % filename)
            print("建议:")
            print("  1. 换代理节点后重跑本脚本 (支持断点续传，不会白下)")
            print("  2. 试试 --tool urllib")
            print("  3. 关闭代理直连: python download_mnist.py --proxy \"\"")
            return 1
        print()

        if not extract_one(filename, raw_md5):
            print("\n[失败] %s 解压失败" % filename)
            return 1
        print()

    print("=" * 52)
    print("全部 4 个文件下载并解压完成，MD5 校验通过")
    print("现在可以运行: python cnn.py")
    print("=" * 52)
    return 0


if __name__ == "__main__":
    sys.exit(main())
