"""Uniform rejection sampling on the configured reachable tabletop workspace."""
import math


def valid_start(point, settings, targets, previous=()):
    x, y = point
    if not (settings["x"][0] <= x <= settings["x"][1] and settings["y"][0] <= y <= settings["y"][1]):
        return False
    if "radius" in settings and not settings["radius"][0] <= math.hypot(x, y) <= settings["radius"][1]:
        return False
    if any(math.dist(point, other) < settings["min_distance"] for other in previous):
        return False
    clearance = settings.get("target_clearance", 0)
    return all(math.dist(point, target) >= clearance for target in targets)


def sample_starts(rng, count, settings, target_settings):
    targets = target_settings.get("positions", []) if target_settings.get("mode") == "fixed" else []
    starts = []
    for _ in range(count):
        for _ in range(10000):
            point = (rng.uniform(*settings["x"]), rng.uniform(*settings["y"]))
            if valid_start(point, settings, targets, starts):
                starts.append(point)
                break
        else:
            raise RuntimeError("Cannot sample a valid cube position in the configured workspace")
    return starts
