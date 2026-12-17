"""Fetch only local ZIP records belonging to the upstream ALFWorld train split."""

from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from pathlib import Path, PurePosixPath
import re
import struct
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import zlib


URL = "https://github.com/alfworld/alfworld/releases/download/0.4.0/json_2.1.2_tw-pddl.zip"
ROOT = Path(__file__).resolve().parents[1] / "third_party/alfworld-v5-20261216"


def fetch(start, end, asset=URL):
    data = bytearray()
    for attempt in range(8):
        offset = start + len(data)
        value = f"{offset}-{end}"
        sep = "&" if "?" in asset else "?"
        request = Request(f"{asset}{sep}kecrl-v5-range={value}-{attempt}", headers={"Range": f"bytes={value}"})
        try:
            with urlopen(request, timeout=35) as response:
                expected = rf"bytes {offset}-{end}/\d+"
                if response.status != 206 or not re.fullmatch(expected, response.headers.get("Content-Range", "")):
                    raise RuntimeError("the upstream server did not honor the precise byte range")
                while chunk := response.read(65536):
                    data.extend(chunk)
        except IncompleteRead as error:
            data.extend(error.partial)
        except HTTPError as error:
            if error.code not in (429, 502, 503, 504) or attempt == 7:
                raise
            time.sleep(min(2**attempt, 8))
        except OSError:
            if attempt == 7:
                raise
        if len(data) == end - start + 1:
            return data
    raise IOError(f"incomplete archive range {start}-{end}")


def entries():
    # HEAD advertises the release size. Range requests never read test members.
    probe = ROOT / "scratch/range.headers"
    if probe.is_file():
        headers = probe.read_text()
        redirects = re.findall(r"^location: (https://release-assets\.githubusercontent\.com/[^\r\n]+)", headers, re.M|re.I)
        totals = re.findall(r"^content-range: bytes \d+-\d+/(\d+)", headers, re.M|re.I)
    else:
        redirects, totals = [], []
    if redirects and totals:
        asset, size = redirects[-1], int(totals[-1])
    else:
        with urlopen(Request(URL, method="HEAD"), timeout=30) as response:
            size = int(response.headers["Content-Length"])
            asset = response.geturl()
    eocd = fetch(size - 22, size - 1, asset)
    signature, _, _, _, count, length, offset, comment = struct.unpack("<4s4H2IH", eocd)
    if signature != b"PK\x05\x06" or comment or offset + length != size - 22:
        raise ValueError("unexpected official archive structure")
    central = fetch(offset, offset + length - 1, asset)
    members, cursor = [], 0
    for _ in range(count):
        fields = struct.unpack_from("<4s6H3I5H2I", central, cursor)
        if fields[0] != b"PK\x01\x02" or fields[3] & 1:
            raise ValueError("invalid central-directory entry")
        n, extra, comment = fields[10:13]
        path = PurePosixPath(central[cursor + 46:cursor + 46 + n].decode())
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("unsafe ZIP path")
        members.append((fields[-1], path, fields[4], fields[7], fields[8], fields[9]))
        cursor += 46 + n + extra + comment
    ordered = sorted(members)
    groups, current = [], []
    for member, following in zip(ordered, [*ordered[1:], (offset,)], strict=True):
        start, path, *_ = member
        allowed = path.parts[:2] == ("json_2.1.1", "train") or path.parts[:1] == ("train",)
        if not allowed or (current and following[0] - current[0][0] > (6 << 20)):
            if current:
                groups.append(current)
            current = []
        if allowed:
            current.append((*member, following[0]))
    if current:
        groups.append(current)
    return asset, groups


def extract(group, asset):
    start = group[0][0]
    games = []
    for _, path, _, crc, _, size, _ in group:
        if path.name == "game.tw-pddl":
            parts = path.parts[1:] if path.parts[0] != "train" else path.parts
            games.append((ROOT.joinpath(*parts),crc,size))
    if all(path.is_file() and not path.is_symlink() and path.stat().st_size == size
           and zlib.crc32(path.read_bytes()) == crc for path,crc,size in games):
        return len(games)
    data = fetch(start, group[-1][-1] - 1, asset)
    total = 0
    for offset, path, encoding, crc, packed, size, _ in group:
        if path.name != "game.tw-pddl":
            continue
        local = offset - start
        sig, _, _, _, _, _, _, _, _, n, ex = struct.unpack_from("<4s5H3I2H", data, local)
        if sig != b"PK\x03\x04" or encoding not in (0, 8):
            raise ValueError("invalid local ZIP member")
        begin = local + 30 + n + ex
        raw = data[begin:begin + packed]
        body = zlib.decompress(raw, -15) if encoding == 8 else raw
        if len(body) != size or zlib.crc32(body) != crc:
            raise IOError("training member checksum failed")
        parts = path.parts[1:] if path.parts[0] != "train" else path.parts
        dst = ROOT.joinpath(*parts)
        if not dst.is_relative_to(ROOT / "train"):
            raise ValueError("training extraction escaped its directory")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            if dst.read_bytes() != body:
                raise IOError("different existing v5 training game")
        else:
            dst.write_bytes(body)
        total += 1
    return total


if __name__ == "__main__":
    asset, groups = entries()
    with ThreadPoolExecutor(max_workers=3) as pool:
        total = sum(pool.map(lambda group: extract(group, asset), groups))
    if total < 3500:
        raise RuntimeError(f"unexpected official training count: {total}")
    print(f"{total} training games, {len(groups)} disjoint train-only payload ranges")
