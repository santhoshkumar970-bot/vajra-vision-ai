import argparse
import base64
import json
import urllib.request
from pathlib import Path


def push_frame_to_engine2(
    server_url: str,
    image_path: str,
    node_id: str = "INTERN1-NODE-01",
    sector_id: str = "SECTOR-NORTH",
    latitude: float | None = None,
    longitude: float | None = None,
    route_mode: str = "AUTO_HYBRID",
) -> dict:
    img_file = Path(image_path)
    if not img_file.exists():
        raise FileNotFoundError(f"Image not found: {img_file}")

    encoded = base64.b64encode(img_file.read_bytes()).decode("ascii")
    body = {
        "node_id": node_id,
        "filename": img_file.name,
        "image_base64": encoded,
        "sector_id": sector_id,
        "latitude": latitude,
        "longitude": longitude,
        "route_mode": route_mode,
    }
    req = urllib.request.Request(
        f"{server_url.rstrip('/')}/api/ingest/node",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Intern 1 Lightweight Frame Sender -> VAJRA Engine 2")
    parser.add_argument("--server", default="http://127.0.0.1:8000", help="Engine 2 base URL (e.g., http://192.168.1.15:8000)")
    parser.add_argument("--image", required=True, help="Path to captured image frame")
    parser.add_argument("--node-id", default="INTERN1-NODE-01", help="Sender node identifier")
    parser.add_argument("--sector", default="SECTOR-NORTH", help="Sector tag (or AUTO)")
    parser.add_argument("--lat", type=float, default=None, help="Optional GPS latitude")
    parser.add_argument("--lon", type=float, default=None, help="Optional GPS longitude")
    parser.add_argument("--route", default="AUTO_HYBRID", help="AUTO_HYBRID | FAST_ONLY | DEEP_OWLV2")
    args = parser.parse_args()

    out = push_frame_to_engine2(
        server_url=args.server,
        image_path=args.image,
        node_id=args.node_id,
        sector_id=args.sector,
        latitude=args.lat,
        longitude=args.lon,
        route_mode=args.route,
    )
    print(json.dumps(out, indent=2))
