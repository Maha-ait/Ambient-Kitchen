"""Download selected, real CC BY produce images directly from public ZIP ranges.

All outputs are under --work. Never extracts arbitrary archive paths. Retains
original-image hashes and source names for reproducibility and duplicate removal.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import random
import struct
import threading
import urllib.request
import zipfile
import zlib

from PIL import Image, ImageOps


class RemoteZip(io.RawIOBase):
    def __init__(self, url: str):
        request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            self.url = response.url
            self.size = int(response.headers["Content-Length"])
        self.position = 0

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else (self.position if whence == 1 else self.size) + offset
        return self.position

    def tell(self):
        return self.position

    def read(self, length=-1):
        length = self.size - self.position if length < 0 else length
        if not length:
            return b""
        data = self.range(self.position, min(self.size, self.position + length) - 1)
        self.position += len(data)
        return data

    def range(self, start, end):
        for attempt in range(3):
            try:
                request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 206:
                        raise ValueError("Server did not honor bounded byte-range request")
                    data = response.read(end - start + 1)
                if len(data) != end - start + 1:
                    raise ValueError("Incomplete range response")
                return data
            except Exception:
                if attempt == 2:
                    raise

    def entry(self, info):
        # UTF-8 archive paths may occupy more bytes than Python character count.
        maximum_header = 30 + len(info.filename.encode("utf-8")) + len(info.extra) + 4096
        chunk = self.range(info.header_offset, min(self.size - 1, info.header_offset + maximum_header + info.compress_size))
        if chunk[:4] != b"PK\x03\x04":
            raise ValueError("Invalid ZIP local header")
        name_size, extra_size = struct.unpack_from("<HH", chunk, 26)
        payload = chunk[30 + name_size + extra_size:30 + name_size + extra_size + info.compress_size]
        if info.compress_type == zipfile.ZIP_DEFLATED:
            payload = zlib.decompress(payload, -15)
        elif info.compress_type == 9:  # ZIP Deflate64 (PKWARE method 9)
            # Python's stdlib zipfile does not implement Deflate64. Keep the
            # decoder optional so ordinary collectors need no extra package.
            try:
                import inflate64
            except ImportError as error:
                raise RuntimeError("Deflate64 ZIP entries require the inflate64 package") from error
            payload = inflate64.Inflater().inflate(payload)
        elif info.compress_type != zipfile.ZIP_STORED:
            # Match Python's ZIP reader for BZIP2 and LZMA entries as well as
            # DEFLATE. Some public datasets mix compression methods by file.
            decompressor = zipfile._get_decompressor(info.compress_type)
            payload = decompressor.decompress(payload)
        if len(payload) != info.file_size or zlib.crc32(payload) != info.CRC:
            raise ValueError("ZIP image CRC mismatch")
        return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    sources = [
        ("BanglaVeg", "https://data.mendeley.com/public-files/datasets/b9rvg4f2st/files/815e9f04-3d17-4eaa-9998-c81aeabfd78f/file_downloaded"),
        ("FruitNet", "https://data.mendeley.com/public-files/datasets/b6fftwbr2v/files/532e56bf-d855-4afd-86fd-2c8c425eb32c/file_downloaded"),
    ]
    mappings = {"Ladies Finger": "bhindi", "Bitter Melon": "karela", "Pointed Gourd": "parwal", "Potato": "potato", "Onion": "red_onion", "Tomato": "tomato", "Guava": "guava"}
    selected = []
    for name, url in sources:
        remote = RemoteZip(url)
        with zipfile.ZipFile(remote) as archive:
            entries = archive.infolist()
        (args.work / f"{name}-entries.json").write_text(json.dumps([entry.filename for entry in entries], indent=2), encoding="utf-8")
        print(name, "entries:", len(entries), "examples:", [entry.filename for entry in entries[:12]], flush=True)
        if args.inspect:
            continue
        grouped = {}
        for entry in entries:
            parts = entry.filename.replace("\\", "/").split("/")
            if Path(parts[-1]).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            label = next((target for source, target in mappings.items() if any(p.split("_")[0].casefold() == source.casefold() for p in parts)), None)
            if name == "FruitNet" and label != "guava":
                continue
            if label:
                grouped.setdefault(label, []).append(entry)
        for label, candidates in sorted(grouped.items()):
            random.Random(42).shuffle(candidates)
            chosen = candidates[:160]
            print(name, label, len(chosen), "of", len(candidates), flush=True)
            selected.extend((name, remote, entry, label) for entry in chosen)
    if args.inspect:
        return
    lock = threading.Lock()
    records = []
    hashes = set()
    root = args.work / "indian_produce_dataset"

    def download(task):
        name, remote, entry, label = task
        payload = remote.entry(entry)
        digest = hashlib.sha256(payload).hexdigest()
        with lock:
            if digest in hashes:
                return
            hashes.add(digest)
        folder = root / label
        folder.mkdir(parents=True, exist_ok=True)
        destination = folder / (digest + ".jpg")
        with Image.open(io.BytesIO(payload)) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((512, 512), Image.Resampling.LANCZOS)
            image.save(destination, "JPEG", quality=92)
        with lock:
            records.append({"source": name, "entry": entry.filename, "original_sha256": digest, "label": label, "file": str(destination.relative_to(args.work))})
            if len(records) % 50 == 0:
                print("Downloaded", len(records), "/", len(selected), flush=True)
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(download, selected))
    (args.work / "public_dataset_provenance.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print("Complete:", len(records), "real images", flush=True)


if __name__ == "__main__":
    main()
