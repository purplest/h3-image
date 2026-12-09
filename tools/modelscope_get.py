#!/usr/bin/env python3
"""Resumable, verified model-file downloads (SPEC part 6, tools table).

usage: modelscope_get.py REPO DEST PATTERN...

  REPO    "owner/name" on the hub (e.g. MiniMax/MiniMax-H3-Image)
  DEST    local directory; repo-relative paths are preserved under it
  PATTERN fnmatch patterns selecting files within the repo (several allowed)

Env:
  H3I_SOURCE           modelscope (default) | huggingface
  H3I_DOWNLOAD_WORKERS parallel downloads (default 4)
  HF_ENDPOINT          huggingface source base (default https://huggingface.co)

Each file downloads via curl into DEST/<path>.part, is verified against the
hub's reported size and SHA-256, then renamed into place. Re-running resumes
partial files; fully downloaded files that verify are skipped.
"""

import concurrent.futures
import fnmatch
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request

MS_API = "https://www.modelscope.cn/api/v1/models"


def _get_json(url):
    req = urllib.request.Request(
        url, headers={"Accept": "application/json", "User-Agent": "h3-image"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def ms_listing(repo):
    """[(path, size, sha256)] for every blob in a ModelScope repo."""
    data = _get_json("%s/%s/repo/files?Recursive=true" % (MS_API, repo))
    if data.get("Code") != 200:
        raise RuntimeError("ModelScope API error for %s: %s" % (repo, data.get("Code")))
    out = []
    for f in data.get("Data", {}).get("Files", []):
        if f.get("Type") != "blob" or f.get("Path") == ".gitattributes":
            continue
        out.append((f["Path"], int(f.get("Size", 0)), f.get("Sha256") or ""))
    return out


def hf_listing(repo):
    """[(path, size, sha256-or-"")] via the HF tree API (LFS oid = sha256)."""
    base = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    out, cursor = [], ""
    while True:
        url = "%s/api/models/%s/tree/main?recursive=true" % (base, repo)
        if cursor:
            url += "&cursor=" + cursor
        req = urllib.request.Request(
            url, headers={"Accept": "application/json", "User-Agent": "h3-image"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            entries = json.load(resp)
            link = resp.headers.get("Link", "")
        for e in entries:
            if e.get("type") != "file":
                continue
            size = int(e.get("size", 0))
            sha = (e.get("lfs") or {}).get("oid", "")
            out.append((e["path"], size, sha))
        cursor = ""
        for part in link.split(","):
            if 'rel="next"' in part:
                seg = part[part.find("<") + 1:part.find(">")].split("cursor=")
                if len(seg) == 2:
                    cursor = seg[1].split("&")[0]
        if not cursor:
            break
    return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 22)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def fetch_one(repo, source, path, size, sha, dest):
    part = dest + ".part"
    os.makedirs(os.path.dirname(part) or ".", exist_ok=True)
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have == size and size > 0:
        pass  # verify below; a complete part skips the transfer
    elif have > size:
        os.remove(part)
    else:
        if source == "modelscope":
            url = "%s/%s/repo?Revision=master&FilePath=%s" % (MS_API, repo, path)
        else:
            base = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
            url = "%s/%s/resolve/main/%s" % (base, repo, path)
        # The ModelScope CDN drops long transfers occasionally (curl 18);
        # every attempt resumes the .part from its current size.
        print("modelscope_get: downloading %s (%.2f GiB)" % (path, size / 2**30),
              flush=True)
        rc = 1
        for attempt in range(6):
            cmd = ["curl", "-sS", "-L", "--fail", "--retry", "5",
                   "--retry-delay", "2", "--retry-all-errors",
                   "-C", "-", "-o", part, url]
            rc = subprocess.call(cmd)
            if rc == 0:
                break
            got = os.path.getsize(part) if os.path.exists(part) else 0
            print("modelscope_get: %s interrupted (curl exit %d at %.2f/%.2f GiB)"
                  "; resuming (%d/6)" % (path, rc, got / 2**30, size / 2**30,
                                         attempt + 1), flush=True)
            time.sleep(min(30, 2 * (attempt + 1)))
        if rc != 0:
            print("modelscope_get: FAIL %s (transfer incomplete after retries)"
                  % path, flush=True)
            return False
    if os.path.getsize(part) != size:
        print("modelscope_get: FAIL %s (size mismatch)" % path, flush=True)
        return False
    if sha:
        if sha256_file(part) != sha:
            print("modelscope_get: FAIL %s (sha256 mismatch)" % path, flush=True)
            return False
    os.replace(part, dest)
    print("modelscope_get: done %s" % path, flush=True)
    return True


def main(argv):
    if len(argv) < 4:
        print("usage: modelscope_get.py REPO DEST PATTERN...", file=sys.stderr)
        return 2
    repo, dest, patterns = argv[1], argv[2], argv[3:]
    source = os.environ.get("H3I_SOURCE", "modelscope")
    if source not in ("modelscope", "huggingface"):
        print("modelscope_get: invalid H3I_SOURCE '%s'" % source, file=sys.stderr)
        return 2
    try:
        workers = int(os.environ.get("H3I_DOWNLOAD_WORKERS", "4"))
    except ValueError:
        workers = 4
    if workers < 1:
        workers = 1

    try:
        files = (ms_listing(repo) if source == "modelscope"
                 else hf_listing(repo))
    except Exception as exc:
        print("modelscope_get: cannot list %s: %s" % (repo, exc), file=sys.stderr)
        return 1

    selected = [f for f in files
                if any(fnmatch.fnmatch(f[0], p) for p in patterns)]
    if not selected:
        print("modelscope_get: no files in %s match %s" % (repo, patterns),
              file=sys.stderr)
        return 1

    todo = [(p, s, h) for (p, s, h) in selected
            if not (os.path.exists(os.path.join(dest, p))
                    and os.path.getsize(os.path.join(dest, p)) == s)]
    if not todo:
        print("modelscope_get: all %d files already present" % len(selected),
              flush=True)
        return 0

    failures = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(fetch_one, repo, source, p, s, h,
                            os.path.join(dest, p)) for (p, s, h) in todo]
        for fut in concurrent.futures.as_completed(futs):
            if not fut.result():
                failures += 1
    if failures:
        print("modelscope_get: %d file(s) failed" % failures, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))