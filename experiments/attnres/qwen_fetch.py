"""Fetch the pinned Qwen4 reference into ignored local storage."""
import fcntl
import hashlib
from pathlib import Path
import shutil
import time
import urllib.request

REV = "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda"
BASE = f"https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/{REV}/UD-IQ4_XS/"
OUT = Path(".local/models/qwen4-35b-iq4xs")
FILES = [
    (20516282464, "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832"),
    (11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
]


def fetch(i, size, digest):
    dest = OUT / f"Qwen4-35B-A3B-UD-IQ4_XS-{i:05d}-of-00002.gguf"
    tmp = dest.with_suffix(".partial")
    if not dest.exists():
        for attempt in range(8):
            start = tmp.stat().st_size if tmp.exists() else 0
            if start == size:
                break
            if start > size or shutil.disk_usage(OUT).free < size-start+5*1024**3:
                raise RuntimeError("invalid partial or insufficient free disk")
            req = urllib.request.Request(BASE+dest.name, headers={"Range":f"bytes={start}-"})
            try:
                with urllib.request.urlopen(req, timeout=60) as response:
                    if response.status == 206:
                        if response.headers.get("Content-Range") != f"bytes {start}-{size-1}/{size}":
                            raise ValueError("unexpected content range")
                    elif response.status != 200 or start:
                        raise ValueError("resume unavailable")
                    with tmp.open("ab") as f:
                        last = time.monotonic()
                        while chunk := response.read(4*1024**2):
                            f.write(chunk)
                            if time.monotonic()-last >= 15:
                                print(i,f.tell(),size)
                                last = time.monotonic()
                if tmp.stat().st_size == size:
                    break
            except OSError as exc:
                print(i,attempt,type(exc).__name__,getattr(exc,"code",None))
                time.sleep(min(30,2**attempt))
    path = dest if dest.exists() else tmp
    if path.stat().st_size != size:
        raise RuntimeError("incomplete file")
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
            raise ValueError("SHA-256 mismatch")
    if path != dest:
        path.rename(dest)
    print("verified",dest.name,digest)


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"fetch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for i,(size,digest) in enumerate(FILES,1):
            fetch(i,size,digest)
