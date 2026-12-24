"""Load local profile JSON and resolve enabled checklists from known classes."""

import json
import re
from datetime import time
from importlib import import_module
from pathlib import Path

from use_cases.base import BaseChecklist
from use_cases.food_hygiene import FoodHygiene
from use_cases.safety_security import SafetySecurity

CHECKLISTS = {"food_hygiene": FoodHygiene, "safety_security": SafetySecurity}


def checklist_class(key):
    """Resolve a built-in ID or a local deployment plugin as module:Class."""
    if key in CHECKLISTS:
        return CHECKLISTS[key]
    if not re.fullmatch(r"[a-z][a-z0-9_]*:[A-Z][A-Za-z0-9_]*", key):
        raise ValueError(f"Unknown checklist: {key}")
    module, name = key.split(":")
    try:
        klass = getattr(import_module(f"use_cases.{module}"), name)
    except (ImportError, AttributeError) as error:
        raise ValueError(f"Cannot load checklist {key}: {error}") from error
    if not isinstance(klass, type) or not issubclass(klass, BaseChecklist):
        raise ValueError(f"Checklist {key} must extend BaseChecklist.")
    return klass


def load_profile(filename):
    path = Path(filename).resolve()
    with path.open(encoding="utf-8") as profile_file:
        profile = json.load(profile_file)
    if not isinstance(profile, dict) or not isinstance(profile.get("cameras"), list) or not profile["cameras"]:
        raise ValueError("A profile requires a nonempty cameras list.")
    if profile.get("nlq_mode", "auto") not in ("auto", "regex", "llm"):
        raise ValueError("nlq_mode must be auto, regex, or llm.")
    if "ollama_model" in profile and profile["ollama_model"] is not None and (
        not isinstance(profile["ollama_model"], str) or not profile["ollama_model"].strip()
    ):
        raise ValueError("ollama_model must be a model name or null.")
    ids = set()
    for index, camera in enumerate(profile["cameras"]):
        camera.setdefault("id", index)
        camera_id = camera["id"]
        if type(camera_id) is not int or camera_id < 0 or camera_id in ids:
            raise ValueError("Camera IDs must be unique nonnegative integers.")
        if not isinstance(camera.get("uri"), str) or not camera["uri"].strip():
            raise ValueError(f"Camera {camera_id} requires a URI.")
        ids.add(camera_id)
        camera.setdefault("name", f"Camera-{camera_id}")
        for key, options in camera.get("checklists", {}).items():
            checklist_class(key)
            if not isinstance(options, dict):
                raise ValueError(f"Invalid checklist options for camera {camera_id}, checklist {key}.")
            validate_zones(options.get("zones", []) + options.get("handwash", []))
    for key in ("pgie_config", "sgie_config", "tracker_config"):
        if key in profile and profile[key] is not None:
            profile[key] = str((path.parent / profile[key]).resolve())
    return profile


def validate_zones(zones):
    names = set()
    for zone in zones:
        name = zone["name"]
        polygon = zone["polygon"]
        if name in names or len(polygon) < 3 or any(
            len(point) != 2 or not all(0 <= coord <= 1 for coord in point)
            for point in polygon
        ):
            raise ValueError("Zones need unique names and at least three normalized [x, y] vertices.")
        for field in ("min_seconds", "lost_after_seconds", "operator_absent_seconds", "crowd_threshold"):
            if field in zone and (type(zone[field]) not in (int, float) or not 0 <= zone[field] < float("inf")):
                raise ValueError(f"Zone {name} requires a nonnegative number for {field}.")
        if "operating_hours" in zone:
            start, end = map(time.fromisoformat, zone["operating_hours"])
            if start.tzinfo is not None or end.tzinfo is not None:
                raise ValueError(f"Operating hours for zone {name} must use local time.")
        names.add(name)


def public_profile(profile, suggestions, feed=None):
    """Build browser-safe labels and overlays without disclosing source URIs."""
    cameras = []
    checklists = {}
    for camera in profile.get("cameras", []):
        zones = []
        enabled = camera.get("checklists", {})
        for key, options in enabled.items():
            if key not in checklists:
                info = checklist_class(key)(options).get_ui_profile()
                checklists[key] = {"id": key, **info}
            zones.extend(
                {"name": zone["name"], "polygon": zone["polygon"]}
                for zone in options.get("zones", []) + options.get("handwash", [])
            )
        camera_id = camera["id"]
        cameras.append({
            "id": camera_id, "name": camera["name"], "location": camera.get("location", ""),
            "zones": zones, "checklist_ids": list(enabled),
            "live": feed.is_live(camera_id) if feed else False,
        })
    chips = profile.get("nlq_suggestions")
    if chips is None:
        chips = list(dict.fromkeys([
            *(chip for checklist in checklists.values() for chip in checklist["nlq_suggestions"]),
            *suggestions,
        ]))
    return {"title": profile.get("title", "FactoryCV Security Dashboard"), "cameras": cameras,
            "checklists": list(checklists.values()), "nlq_suggestions": chips}
