"""Identity-bound cup state for initialization and later tracking milestones.

This module deliberately does not associate detections by screen position.
Callers must name the permanent track explicitly when updating its geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


CUP_IDS = ("CUP_A", "CUP_B", "CUP_C")
CUP_COLORS = {
    "CUP_A": {"name": "green", "hex": "#00FF00", "bgr": (0, 255, 0)},
    "CUP_B": {"name": "blue", "hex": "#0080FF", "bgr": (255, 128, 0)},
    "CUP_C": {"name": "orange", "hex": "#FFA500", "bgr": (0, 165, 255)},
}


@dataclass
class CupIdentity:
    cup_id: str
    bbox: tuple[int, int, int, int]
    center: tuple[int, int]
    color_name: str
    color_hex: str


class CupIdentityRegistry:
    """Exactly three permanent identities with explicit-ID geometry updates."""

    def __init__(self, tracks: Iterable[CupIdentity]):
        items = list(tracks)
        ids = [item.cup_id for item in items]
        if len(items) != 3:
            raise ValueError("Exactly three cup identities are required")
        if len(set(ids)) != len(ids):
            raise ValueError("Cup IDs must be unique")
        if set(ids) != set(CUP_IDS):
            raise ValueError(f"Cup IDs must be exactly {', '.join(CUP_IDS)}")
        for item in items:
            expected = CUP_COLORS[item.cup_id]
            if item.color_name != expected["name"] or item.color_hex.upper() != expected["hex"]:
                raise ValueError(f"{item.cup_id} must retain its fixed {expected['name']} display color")
            _validate_bbox(item.bbox)
        self._tracks = {item.cup_id: item for item in items}

    @property
    def tracks(self) -> tuple[CupIdentity, ...]:
        return tuple(self._tracks[cup_id] for cup_id in CUP_IDS)

    def get(self, cup_id: str) -> CupIdentity:
        try:
            return self._tracks[cup_id]
        except KeyError as exc:
            raise ValueError(f"Unknown permanent cup ID: {cup_id}") from exc

    def update_geometry(self, cup_id: str, bbox: tuple[int, int, int, int]) -> CupIdentity:
        """Update a named track's box without changing its ID or color."""
        track = self.get(cup_id)
        _validate_bbox(bbox)
        x, y, width, height = bbox
        track.bbox = bbox
        track.center = (x + width // 2, y + height // 2)
        return track


def _validate_bbox(bbox: tuple[int, int, int, int]) -> None:
    if len(bbox) != 4 or any(not isinstance(value, int) for value in bbox):
        raise ValueError("Bounding box must contain four integer values [x, y, width, height]")
    if bbox[0] < 0 or bbox[1] < 0 or bbox[2] <= 0 or bbox[3] <= 0:
        raise ValueError("Bounding box origin must be nonnegative and dimensions positive")
