"""Download kitchen1, diningroom, and ultramodern blends from the VisionSim bucket.

The public bucket is ``s3://public-datasets`` at ``https://web.s3.wisc.edu``.
Rendered ``*_0.zip`` sequences are not blends. A listing that has no ``.blend``
for a room stops with ``reason=blend_not_in_dataset`` and does not download
the normals or flow trees.
"""

from __future__ import annotations

import http.cookiejar
import re
import subprocess
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUCKET = "s3://public-datasets/visionsim/"
ENDPOINT = "https://web.s3.wisc.edu"
ROOMS = ("kitchen1", "diningroom", "ultramodern")


def list_keys_http() -> list[str]:
    """ListObjectsV2 on the public endpoint when the aws CLI is not installed."""
    keys = []
    token = None
    while True:
        query = {"list-type": "2", "prefix": "visionsim/", "max-keys": "1000"}
        if token:
            query["continuation-token"] = token
        url = "https://web.s3.wisc.edu/public-datasets?" + urllib.parse.urlencode(query)
        with urllib.request.urlopen(url, timeout=60) as response:
            payload = response.read()
        root = ET.fromstring(payload)
        namespace = ""
        if root.tag.startswith("{"):
            namespace = root.tag.split("}")[0] + "}"
        keys.extend(item.text or "" for item in root.findall(f"{namespace}Contents/{namespace}Key") if item.text)
        truncated = root.find(f"{namespace}IsTruncated")
        next_token = root.find(f"{namespace}NextContinuationToken")
        if truncated is None or (truncated.text or "").lower() != "true" or next_token is None or not next_token.text:
            break
        token = next_token.text
    return keys


def list_keys() -> list[str]:
    try:
        completed = subprocess.run(
            [
                "aws",
                "s3",
                "ls",
                "--recursive",
                BUCKET,
                "--endpoint-url",
                ENDPOINT,
                "--no-sign-request",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as exc:
        print(f"event=blend_listing reason=aws_missing detail={exc}", flush=True)
        try:
            return list_keys_http()
        except Exception as http_error:
            print(f"event=blend_listing reason=list_failed detail={http_error}", flush=True)
            raise SystemExit(1) from http_error
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip().replace(" ", "_")[:400]
        print(f"event=blend_listing reason=aws_failed detail={detail}", flush=True)
        raise SystemExit(completed.returncode or 1)
    keys = []
    for line in completed.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 4:
            keys.append(parts[-1])
    return keys


def blend_key(keys: list[str], room: str) -> str | None:
    matches = [key for key in keys if room in key and key.endswith(".blend")]
    if not matches:
        return None
    return sorted(matches, key=len)[0]


def install(key: str, room: str) -> Path:
    destination = ROOT / "reports" / "multimodal_frames" / room / "props" / "scene.blend"
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = f"s3://public-datasets/{key}" if not key.startswith("visionsim/") else f"s3://public-datasets/{key}"
    if not key.startswith("visionsim/") and not key.startswith("s3://"):
        source = f"s3://public-datasets/{key}"
    completed = subprocess.run(
        [
            "aws",
            "s3",
            "cp",
            source,
            str(destination),
            "--endpoint-url",
            ENDPOINT,
            "--no-sign-request",
        ],
        check=False,
    )
    if completed.returncode != 0 or not destination.is_file():
        print(f"event=blend_download reason=copy_failed scene={room} key={key}", flush=True)
        raise SystemExit(completed.returncode or 1)
    print(f"event=blend_download scene={room} path={destination} bytes={destination.stat().st_size}", flush=True)
    return destination


DOCS_RST = "https://raw.githubusercontent.com/wision-lab/visionsim/master/docs/source/quick-start.rst"
ROOM_FILE = {"kitchen1": "kitchen1.blend", "diningroom": "diningroom.blend", "ultramodern": "ultramodern.blend"}


def drive_folder_id() -> str | None:
    request = urllib.request.Request(DOCS_RST, headers={"User-Agent": "sensor_sim"})
    with urllib.request.urlopen(request, timeout=30) as response:
        text = response.read().decode("utf-8", "replace")
    match = re.search(r"drive/folders/([A-Za-z0-9_-]+)", text)
    return None if match is None else match.group(1)


def drive_files(folder_id: str) -> dict[str, str]:
    url = f"https://drive.google.com/embeddedfolderview?id={folder_id}"
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        text = response.read().decode("utf-8", "replace")
    found = {}
    for entry_id, title in re.findall(r'id="entry-([A-Za-z0-9_-]+)".*?flip-entry-title[^>]*>([^<]+)', text, re.S):
        found[title] = entry_id
        if title == "assets":
            found.update(drive_files(entry_id))
    return found


def download_drive(file_id: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    url = f"https://drive.google.com/uc?export=download&id={file_id}"
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with opener.open(request, timeout=60) as response:
        payload = response.read()
        content_type = response.headers.get("Content-Type", "")
        final_url = response.geturl()
    if "text/html" in content_type:
        text = payload.decode("utf-8", "replace")
        form = text[text.find("<form"):text.find("</form>")]
        fields = re.findall(r'name="([^"]+)" value="([^"]*)"', form)
        if not fields:
            raise RuntimeError("reason=drive_confirm_missing")
        action = "https://drive.usercontent.google.com/download"
        action_match = re.search(r'action="([^"]+)"', form)
        if action_match:
            action = action_match.group(1)
        url = action + "?" + urllib.parse.urlencode(fields)
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with opener.open(request, timeout=180) as response:
            payload = response.read()
            final_url = response.geturl()
    if payload[:20].lstrip().startswith(b"<!DOCTYPE") or payload[:15].lstrip().startswith(b"<html"):
        raise RuntimeError(f"reason=drive_html url={final_url}")
    destination.write_bytes(payload)
    print(
        f"event=blend_download scene={destination.parent.parent.name} path={destination} bytes={destination.stat().st_size}",
        flush=True,
    )


def install_from_drive(missing: list[str]) -> list[str]:
    try:
        folder = drive_folder_id()
        files = {} if folder is None else drive_files(folder)
    except Exception as exc:
        print(f"event=blend_listing reason=drive_list_failed detail={exc}", flush=True)
        return missing
    print(f"event=blend_listing drive_files={','.join(sorted(files))}", flush=True)
    still = []
    for room in missing:
        name = ROOM_FILE[room]
        file_id = files.get(name)
        if file_id is None:
            still.append(room)
            continue
        destination = ROOT / "reports" / "multimodal_frames" / room / "props" / "scene.blend"
        download_drive(file_id, destination)
    return still


def main() -> None:
    keys = list_keys()
    interesting = [key for key in keys if any(room in key for room in ROOMS)]
    print(f"event=blend_listing count={len(interesting)}", flush=True)
    for key in interesting:
        if key.endswith(".blend") or key.endswith(".zip"):
            print(f"event=blend_listing key={key}", flush=True)
    missing = []
    for room in ROOMS:
        key = blend_key(keys, room)
        if key is None:
            missing.append(room)
            continue
        install(key, room)
    if missing:
        missing = install_from_drive(missing)
    if missing:
        print(
            f"event=blend_listing reason=blend_not_in_dataset scenes={','.join(missing)}",
            flush=True,
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
