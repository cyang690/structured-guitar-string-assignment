"""按需从 Zenodo GuitarSet `audio_mono-mic.zip` 中用 HTTP Range 抽取单个曲目 wav。

用法: python scripts/download_guitarset_track.py [track_id]
默认: 00_Rock3-117-Bb_solo
输出: external/guitarset/audio_mono-mic/<track_id>.wav

原理: 只下载 zip 末尾的中央目录 (~几十 KB) + 目标文件的局部字节段 (1-3 MB),
不下载整个 527 MB zip。
"""
import json
import struct
import sys
import time
import urllib.request
import zlib
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
RECORD = "3371780"          # GuitarSet on Zenodo
ZIP_KEY = "audio_mono-mic.zip"
OUT_DIR = PROJ / "external" / "guitarset" / "audio_mono-mic"

track_id = sys.argv[1] if len(sys.argv) > 1 else "00_Rock3-117-Bb_solo"
out_path = OUT_DIR / f"{track_id}.wav"


def http(url: str, rng: str | None = None):
    headers = {"User-Agent": "guitar-tab-project/1.0"}
    if rng:
        headers["Range"] = rng
    req = urllib.request.Request(url, headers=headers)
    return urllib.request.urlopen(req, timeout=120)


def fetch_range(url: str, start: int, end: int) -> bytes:
    """下载 [start, end] 闭区间字节, 校验 206。"""
    with http(url, f"bytes={start}-{end}") as r:
        if r.status != 206:
            raise RuntimeError(f"期望 206 Partial Content, 实际 {r.status}")
        total = end - start + 1
        buf = bytearray()
        while len(buf) < total:
            chunk = r.read(min(1 << 20, total - len(buf)))
            if not chunk:
                raise RuntimeError(f"下载中断: {len(buf)}/{total} 字节")
            buf.extend(chunk)
        return bytes(buf)


if out_path.exists():
    print(f"已存在: {out_path}")
    sys.exit(0)

# ---- 1. 记录元数据 -> zip 直链与大小 ----
with http(f"https://zenodo.org/api/records/{RECORD}") as r:
    meta = json.load(r)
files = {f["key"]: f for f in meta["files"]}
assert ZIP_KEY in files, f"zip 未找到, 可用: {sorted(files)}"
zip_url = files[ZIP_KEY]["links"]["self"]
zip_size = files[ZIP_KEY]["size"]
print(f"zip: {ZIP_KEY}  {zip_size / 1e6:.1f} MB  (仅抽取 1 个文件)")

# ---- 2. 末尾 64KB 找 EOCD, 定位中央目录 ----
tail = fetch_range(zip_url, zip_size - 65536, zip_size - 1)
eocd_pos = tail.rfind(b"PK\x05\x06")
assert eocd_pos >= 0, "EOCD 未找到"
_, _, _, _, n_total, cd_size, cd_offset = struct.unpack(
    "<HHHHIIH", tail[eocd_pos + 4:eocd_pos + 22])
assert cd_offset != 0xFFFFFFFF, "ZIP64 暂不支持"
print(f"中央目录: offset={cd_offset}, size={cd_size}, entries={n_total}")

cd = fetch_range(zip_url, cd_offset, cd_offset + cd_size - 1)

# ---- 3. 解析中央目录, 找目标条目 ----
entries = {}
pos = 0
while pos < len(cd) and cd[pos:pos + 4] == b"PK\x01\x02":
    (method, _, crc, csize, usize, namelen, extralen, commentlen,
     _, _, eattr, offset) = struct.unpack("<HHIIIHHHHHII", cd[pos + 10:pos + 42])
    name = cd[pos + 46:pos + 46 + namelen].decode("utf-8")
    extra = cd[pos + 46 + namelen:pos + 46 + namelen + extralen]
    # ZIP64 扩展字段 (id 0x0001) 覆盖 csize/usize/offset
    if usize == 0xFFFFFFFF or csize == 0xFFFFFFFF or offset == 0xFFFFFFFF:
        ep = 0
        while ep + 4 <= len(extra):
            eid, esz = struct.unpack("<HH", extra[ep:ep + 4])
            body = extra[ep + 4:ep + 4 + esz]
            if eid == 1:
                bp = 0
                if usize == 0xFFFFFFFF:
                    usize = struct.unpack("<Q", body[bp:bp + 8])[0]; bp += 8
                if csize == 0xFFFFFFFF:
                    csize = struct.unpack("<Q", body[bp:bp + 8])[0]; bp += 8
                if offset == 0xFFFFFFFF:
                    offset = struct.unpack("<Q", body[bp:bp + 8])[0]
            ep += 4 + esz
    entries[name] = dict(method=method, crc=crc, csize=csize,
                         usize=usize, eattr=eattr, offset=offset)
    pos += 46 + namelen + extralen + commentlen

target_name = f"{track_id}.wav"
hits = [n for n in entries if n.endswith(target_name)]
if not hits:
    rock = sorted(n for n in entries if "Rock" in n and "solo" in n)[:10]
    raise SystemExit(f"zip 内未找到 {target_name}。Rock solo 示例: {rock}")
name = hits[0]
e = entries[name]
print(f"条目: {name}  原始 {e['usize'] / 1e6:.2f} MB  method={e['method']}")

# ---- 4. 下载 [局部头 + 数据] 字节段 ----
hdr = fetch_range(zip_url, e["offset"], e["offset"] + 29)
assert hdr[:4] == b"PK\x03\x04", "局部头签名错误"
l_namelen, l_extralen = struct.unpack("<HH", hdr[26:30])
data_start = e["offset"] + 30 + l_namelen + l_extralen
blob = fetch_range(zip_url, data_start, data_start + e["csize"] - 1)
print(f"已下载字节段: {e['csize'] / 1e6:.2f} MB")

# ---- 5. 解压 + CRC 校验 + 落盘 ----
if e["method"] == 0:
    raw = blob
elif e["method"] == 8:
    raw = zlib.decompressobj(-15).decompress(blob)
else:
    raise RuntimeError(f"不支持的压缩方法 {e['method']}")
assert len(raw) == e["usize"], f"解压尺寸不符: {len(raw)} != {e['usize']}"
assert zlib.crc32(raw) & 0xFFFFFFFF == e["crc"], "CRC 校验失败"
assert raw[:4] == b"RIFF", "不是 wav 文件"

OUT_DIR.mkdir(parents=True, exist_ok=True)
out_path.write_bytes(raw)

import wave
with wave.open(str(out_path), "rb") as w:
    print(f"保存: {out_path}")
    print(f"  通道={w.getnchannels()}  采样率={w.getframerate()}  "
          f"时长={w.getnframes() / w.getframerate():.2f}s")
