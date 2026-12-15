import argparse
import base64
import json
import shutil
import time
import urllib.request
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def post_json(url: str, payload: dict, api_key: str | None = None, timeout: int = 60) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-VAJRA-Key"] = api_key
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def send_heartbeat(server_url: str, node_id: str, sector_id: str, api_key: str | None = None) -> None:
    try:
        post_json(
            f"{server_url.rstrip('/')}/api/nodes/heartbeat",
            {"node_id": node_id, "sector_id": sector_id, "source_type": "FOLDER_SYNC_DAEMON"},
            api_key=api_key,
            timeout=10,
        )
    except Exception as exc:
        print(f"[{node_id}] Heartbeat warning: {exc}")


def sync_folder_once(
    server_url: str,
    watch_dir: Path,
    sent_dir: Path,
    node_id: str,
    sector_id: str,
    api_key: str | None = None,
    route_mode: str = "AUTO_HYBRID",
) -> int:
    watch_dir.mkdir(parents=True, exist_ok=True)
    sent_dir.mkdir(parents=True, exist_ok=True)

    files = sorted([p for p in watch_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    pushed = 0
    for img_path in files:
        encoded = base64.b64encode(img_path.read_bytes()).decode("ascii")
        res = post_json(
            f"{server_url.rstrip('/')}/api/ingest/node",
            {
                "node_id": node_id,
                "filename": img_path.name,
                "image_base64": encoded,
                "sector_id": sector_id,
                "route_mode": route_mode,
            },
            api_key=api_key,
        )
        shutil.move(str(img_path), str(sent_dir / f"{int(time.time())}_{img_path.name}"))
        pushed += 1
        print(
            f"[{node_id}] Pushed {img_path.name} -> event #{res.get('event_id')} "
            f"({res.get('max_severity', res.get('status'))})"
        )
    return pushed


def run_daemon(
    server_url: str,
    watch_dir: Path,
    node_id: str = "INTERN1-NODE-01",
    sector_id: str = "SECTOR-NORTH",
    api_key: str | None = None,
    poll_sec: float = 3.0,
    route_mode: str = "AUTO_HYBRID",
) -> None:
    sent_dir = watch_dir / "sent"
    print(f"[{node_id}] Syncing {watch_dir} -> {server_url} (sector={sector_id}, poll={poll_sec}s)")
    send_heartbeat(server_url, node_id, sector_id, api_key=api_key)
    last_hb = time.time()

    try:
        while True:
            sync_folder_once(server_url, watch_dir, sent_dir, node_id, sector_id, api_key=api_key, route_mode=route_mode)
            if (time.time() - last_hb) >= 30.0:
                send_heartbeat(server_url, node_id, sector_id, api_key=api_key)
                last_hb = time.time()
            time.sleep(poll_sec)
    except KeyboardInterrupt:
        print(f"\n[{node_id}] Sync daemon stopped.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Intern 1 Authenticated Folder Sync Daemon -> VAJRA Engine 2")
    parser.add_argument("--server", default="http://127.0.0.1:8000", help="Engine 2 URL (e.g., http://192.168.1.25:8000)")
    parser.add_argument("--watch-dir", default="intern1_outbox", help="Folder where Intern 1 saves frames")
    parser.add_argument("--node-id", default="INTERN1-NODE-01", help="Node identifier shown on Engine 2 UI")
    parser.add_argument("--sector", default="SECTOR-NORTH", help="Sector tag or AUTO")
    parser.add_argument("--api-key", default=None, help="Shared X-VAJRA-Key printed when Engine 2 starts")
    parser.add_argument("--poll", type=float, default=3.0, help="Seconds between folder scans")
    parser.add_argument("--route", default="AUTO_HYBRID", help="AUTO_HYBRID | FAST_ONLY | DEEP_OWLV2")
    args = parser.parse_args()

    run_daemon(
        server_url=args.server,
        watch_dir=Path(args.watch_dir),
        node_id=args.node_id,
        sector_id=args.sector,
        api_key=args.api_key,
        poll_sec=args.poll,
        route_mode=args.route,
    )
