"""Ordered HTTP ranges and verified raw DEFLATE restart points for the LoVR tar."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import base64
from email.utils import parsedate_to_datetime
import hashlib
import json
import os
from threading import Lock
import time
import zlib

import requests

MIB = 1024**2
CHUNK = 4*MIB
_cooldown = Lock()
_retry_at = 0.0


def wait_for_range():
    while True:
        with _cooldown:
            remaining = _retry_at-time.monotonic()
        if remaining <= 0:
            return
        time.sleep(remaining)


def rate_limited(header, attempt):
    global _retry_at
    try:
        delay = int(header)
    except (TypeError, ValueError):
        try:
            delay = parsedate_to_datetime(header).timestamp()-time.time()
        except (TypeError, ValueError, OverflowError):
            delay = 0
    delay = max(delay, min(480, 30*2**attempt))
    with _cooldown:
        _retry_at = max(_retry_at, time.monotonic()+delay)
    return delay


def fetch(path, size, start, length):
    end = start+length-1
    host = os.getenv("HF_ENDPOINT") or "https://hf-mirror.com"
    url = host.rstrip("/")+"/datasets/"+path
    for attempt in range(6):
        wait_for_range()
        try:
            with requests.get(url, stream=True, timeout=(10,45), headers={
                    "Range": f"bytes={start}-{end}", "Accept-Encoding":"identity"}) as response:
                if response.status_code == 429:
                    delay = rate_limited(response.headers.get("Retry-After"), attempt)
                    print(f"LoVR HTTP 429 at {start}, cooldown {delay:.0f}s", flush=True)
                    if attempt < 5:
                        continue
                if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                    raise IOError(f"Invalid range response {response.status_code}")
                block = response.content
                if len(block) != length:
                    raise IOError("Short range")
                return block
        except (requests.RequestException, OSError) as exc:
            print("LoVR retry", path.split("/")[-1], start, type(exc).__name__, flush=True)
            if attempt == 5:
                raise
            time.sleep(2+attempt)


def ranges(parts, start):
    for path, size in parts:
        while start < size:
            length = min(CHUNK, size-start)
            yield path, size, start, length
            start += length
        start -= size


def restart_point(block, plain):
    # A DEFLATE stored block ends on a byte boundary. Verify its successor
    # against the sequential decoder before keeping its 32 KiB history.
    i = block.find(b"\0")
    while 0 <= i < len(block)-5:
        length = int.from_bytes(block[i+1:i+3], "little")
        end = i+5+length
        if (length >= 1024 and end+65536 < len(block)
                and length ^ int.from_bytes(block[i+3:i+5], "little") == 65535):
            pos = plain.find(block[i+5:end])
            if pos >= 0 and pos+length >= 32768:
                pos += length
                history = plain[pos-32768:pos]
                try:
                    check = zlib.decompressobj(-15, zdict=history).decompress(block[end:end+65536])
                except zlib.error:
                    check = b""
                if len(check) >= 32768 and plain.startswith(check, pos):
                    return end, pos, base64.b64encode(history).decode()
        i = block.find(b"\0", i+1)


class Reader:
    def __init__(self, parts, cache):
        self.path = cache/"resume-v1.json"
        self.parts = parts
        self.state = {}
        self.offset = self.position = self.origin = 0
        self.decoder = zlib.decompressobj(31)
        if self.path.exists():
            payload, digest = json.loads(self.path.read_bytes())
            if hashlib.sha256(payload.encode()).hexdigest() != digest:
                raise ValueError("Damaged LoVR checkpoint")
            self.state = json.loads(payload)
            if self.state["parts"] != list(map(list, parts)):
                raise ValueError("LoVR source changed")
            self.offset, self.position, history = self.state["point"]
            self.origin = self.state["member"]
            self.decoder = zlib.decompressobj(-15, zdict=base64.b64decode(history))
        self.points = deque(maxlen=4)
        self.buffer = b""
        self.last_save = self.offset
        workers = int(os.getenv("LOVR_WORKERS", "4"))
        if not 1 <= workers <= 8:
            raise ValueError("LOVR_WORKERS must be 1..8")
        self.pool = ThreadPoolExecutor(workers)
        self.jobs = iter(ranges(parts, self.offset))
        self.pending = deque()
        self.start = time.monotonic()
        self.initial = self.offset
        print("LoVR start MiB", self.offset//MIB, "workers", workers, flush=True)
        for _ in range(workers):
            self.schedule()

    def schedule(self):
        job = next(self.jobs, None)
        if job:
            self.pending.append(self.pool.submit(fetch, *job))

    def read(self, n):
        while not self.buffer and self.pending:
            block = self.pending.popleft().result()
            self.schedule()
            plain = self.decoder.decompress(block)
            if self.offset-self.last_save >= 12*MIB:
                point = restart_point(block, plain)
                if point:
                    end, pos, history = point
                    self.points.append((self.offset+end, self.position+pos, history))
            self.buffer = plain[max(0,self.origin-self.position):]
            self.position += len(plain)
            self.offset += len(block)
            speed = (self.offset-self.initial)/MIB/max(.001,time.monotonic()-self.start)
            print(f"LoVR {self.offset//MIB} MiB | {speed:.2f} MiB/s", flush=True)
        result, self.buffer = self.buffer[:n], self.buffer[n:]
        return result

    def save(self, member, cohort, seen):
        boundary = self.origin+member.offset
        for point in reversed(self.points):
            if point[1] <= boundary:
                payload = json.dumps(dict(parts=self.parts, point=point, member=boundary,
                    cohort=cohort, seen={v:sorted(ids) for v,ids in seen.items()}))
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps([payload, hashlib.sha256(payload.encode()).hexdigest()]), encoding="utf8")
                tmp.replace(self.path)
                self.last_save = self.offset
                self.points.clear()
                print("LoVR checkpoint MiB", point[0]//MIB, flush=True)
                break

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
