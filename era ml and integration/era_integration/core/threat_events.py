"""Discord embed builders for the three new alert types. Pure functions: dict in, dict out.

Plug into ERA's core/notification the same way as the existing event builders (see events.py there):
the returned dict is a Discord embed payload. Colours: red = weapon/gesture, orange = helmet.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

LABELS = {
    "head_no_helmet": "Rider without helmet", "fighting": "Fighting", "pointing_weapon": "Weapon pointed at person",
    "threat_swing": "Threatening swing", "knife": "Knife", "gun": "Gun",
}


def _base(title: str, colour: int, camera_id: str, ts: float, fields: list, image_url: Optional[str]) -> dict:
    e = {"title": title, "color": colour, "timestamp": datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(),
         "fields": [{"name": "Camera", "value": str(camera_id), "inline": True}] + fields,
         "footer": {"text": "ERA - automatic detection, needs human review"}}
    if image_url:
        e["image"] = {"url": image_url}
    return e


def helmet_embed(camera_id: str, ts: float, riders_without: int, riders_total: int, score: float,
                 image_url: Optional[str] = None) -> dict:
    return _base("Motorcycle helmet violation", 0xE67E22, camera_id, ts, [
        {"name": "Riders without helmet", "value": f"{riders_without} of {riders_total}", "inline": True},
        {"name": "Confidence", "value": f"{score:.0%}", "inline": True}], image_url)


def weapon_embed(camera_id: str, ts: float, cls: str, score: float, image_url: Optional[str] = None) -> dict:
    return _base("Possible weapon detected", 0xC0392B, camera_id, ts, [
        {"name": "Type", "value": LABELS.get(cls, cls), "inline": True},
        {"name": "Confidence", "value": f"{score:.0%}", "inline": True}], image_url)


def gesture_embed(camera_id: str, ts: float, cls: str, score: float, track_id: int,
                  image_url: Optional[str] = None) -> dict:
    return _base("Threatening gesture detected", 0xC0392B, camera_id, ts, [
        {"name": "Gesture", "value": LABELS.get(cls, cls), "inline": True},
        {"name": "Confidence", "value": f"{score:.0%}", "inline": True},
        {"name": "Track", "value": str(track_id), "inline": True}], image_url)
