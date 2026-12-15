"""Download the 100 Hz half of PTB-XL 1.0.3 without fetching the whole 1.84 GB archive.

The official zip on PhysioNet's public S3 mirror supports HTTP range requests. We read its
central directory, work out which byte ranges hold the metadata and the ``records100``
waveforms, fetch only those (resumable, in parallel), and extract them. Every extracted
member is checked against the CRC-32 stored in the archive.

Uses the standard library only, so it can run before the dependencies are installed.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

URL = "https://physionet-open.s3.amazonaws.com/ptb-xl/ptb-xl-1.0.3.zip"
CHUNK = 4 * 1024 * 1024
TAIL = 64 * 1024  # holds the end-of-archive records
METADATA = {"ptbxl_database.csv", "scp_statements.csv", "LICENSE.txt"}


def wanted(name: str) -> bool:
    parts = name.split("/")
    return parts[-1] in METADATA or ("records100" in parts and not name.endswith("/"))


def remote_size() -> int:
    request = urllib.request.Request(URL, method="HEAD")
    with urllib.request.urlopen(request, timeout=60) as response:
        return int(response.headers["Content-Length"])


def fetch(start: int, end: int, attempts: int = 12) -> bytes:
    """Fetch bytes ``start..end`` inclusive, retrying on dropped connections."""
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status != 206:
                    raise OSError(f"server ignored the range request ({response.status})")
                body = response.read()
            if len(body) == end - start + 1:
                return body
        except OSError:
            if attempt == attempts - 1:
                raise
        time.sleep(min(2**attempt, 30))
    raise OSError(f"could not fetch bytes {start}-{end}")


def central_directory_offset(tail: bytes) -> int:
    """Read where the central directory starts, from the zip64 record if there is one."""
    zip64 = tail.rfind(b"PK\x06\x06")
    if zip64 >= 0:
        return struct.unpack_from("<Q", tail, zip64 + 48)[0]
    return struct.unpack_from("<I", tail, tail.rindex(b"PK\x05\x06") + 16)[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("data/raw/ptb-xl"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    partial = args.out / "ptb-xl-1.0.3.partial.zip"
    state_file = args.out / "download-state.json"

    size = remote_size()
    done: set[int] = set()
    if partial.exists() and partial.stat().st_size == size and state_file.exists():
        done = set(json.loads(state_file.read_text()))
    else:
        with partial.open("wb") as handle:
            handle.truncate(size)

    tail = fetch(size - TAIL, size - 1)
    directory = fetch(central_directory_offset(tail), size - 1)
    with partial.open("r+b") as handle:
        handle.seek(size - len(directory))
        handle.write(directory)

    with zipfile.ZipFile(partial) as archive:
        ordered = sorted(archive.infolist(), key=lambda item: item.header_offset)
        central_start = archive.start_dir
    members = [item for item in ordered if wanted(item.filename)]
    chunks: set[int] = set()
    for item, following in zip(ordered, [*ordered[1:], None], strict=True):
        if wanted(item.filename):
            stop = following.header_offset if following else central_start
            chunks.update(range(item.header_offset // CHUNK, (stop - 1) // CHUNK + 1))
    todo = sorted(chunks - done)
    print(f"{len(members)} files in {len(chunks) * CHUNK / 1e6:.0f} MB; {len(todo)} chunks to go")

    started = time.time()
    with partial.open("r+b") as handle, ThreadPoolExecutor(args.workers) as pool:
        jobs = {
            pool.submit(fetch, index * CHUNK, min((index + 1) * CHUNK, size) - 1): index
            for index in todo
        }
        for count, job in enumerate(as_completed(jobs), 1):
            index = jobs[job]
            handle.seek(index * CHUNK)
            handle.write(job.result())
            handle.flush()
            done.add(index)
            state_file.write_text(json.dumps(sorted(done)))
            if count % 10 == 0 or count == len(todo):
                rate = count * CHUNK / 1e6 / (time.time() - started)
                print(f"  {count}/{len(todo)} chunks, {rate:.2f} MB/s", flush=True)

    root = args.out.resolve()
    with zipfile.ZipFile(partial) as archive:
        for item in members:
            relative = item.filename.split("/", 1)[1]  # drop the archive's top-level folder
            target = (root / relative).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"unsafe path in archive: {item.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(item))  # read() verifies the CRC-32

    partial.unlink()
    state_file.unlink()
    print(f"PTB-XL (100 Hz) is ready in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
