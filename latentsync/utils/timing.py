"""Opt-in per-phase timing for ComplexSync inference.

Disabled runs use NullTimer and do not synchronize the GPU. Enabled runs
synchronize before and after each section so the measured time includes the
GPU work, not only the launch.
"""

import time
from contextlib import contextmanager, nullcontext

import torch


def _median(values):
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


class StageTimer:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self._sections = {}
        self._meta = {}
        self._wall_start = None
        self._wall_end = None

    def set_meta(self, **kwargs):
        self._meta.update(kwargs)

    def mark_wall_start(self):
        if not self.enabled:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._wall_start = time.perf_counter()

    def mark_wall_end(self):
        if not self.enabled:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._wall_end = time.perf_counter()

    @contextmanager
    def section(self, name, frames=None):
        if not self.enabled:
            yield
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            yield
        finally:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            rec = self._sections.setdefault(
                name, {"seconds": 0.0, "calls": 0, "frames": 0, "ms": []}
            )
            rec["seconds"] += elapsed
            rec["calls"] += 1
            if frames is not None:
                rec["frames"] += int(frames)
            if name == "unet":
                rec["ms"].append(elapsed * 1000.0)

    def wall_total_s(self):
        if self._wall_start is None or self._wall_end is None:
            return None
        return self._wall_end - self._wall_start

    def section_sum_s(self):
        return sum(rec["seconds"] for rec in self._sections.values())

    def _unet_stats(self):
        frames = self._meta.get("frames") or 0
        steps = self._meta.get("num_inference_steps") or 0
        unet = self._sections.get("unet")
        ms = list(unet["ms"]) if unet else []
        unet_calls = len(ms)
        if steps and unet_calls and unet_calls % steps == 0:
            windows = unet_calls // steps
        else:
            windows = unet_calls or None
        total_s = unet["seconds"] if unet else 0.0
        per_frame = (total_s * 1000.0 / frames) if frames else None
        return {
            "frames": frames or None,
            "windows": windows,
            "unet_calls": unet_calls,
            "unet_batch": self._meta.get("unet_batch"),
            "unet_ms_per_call_median_excl_first": _median(ms[1:]) if len(ms) > 1 else None,
            "unet_ms_first_call": ms[0] if ms else None,
            "unet_ms_per_output_frame": per_frame,
        }

    def to_dict(self):
        if not self.enabled:
            return {}
        sections = {}
        for name, rec in self._sections.items():
            sections[name] = {
                "seconds": rec["seconds"],
                "calls": rec["calls"],
                "frames": rec["frames"],
            }
        payload = {
            "sections": sections,
            "section_sum_s": self.section_sum_s(),
            "wall_total_s": self.wall_total_s(),
        }
        payload.update(self._unet_stats())
        if payload["wall_total_s"] is not None:
            payload["unaccounted_s"] = payload["wall_total_s"] - payload["section_sum_s"]
        for key, value in self._meta.items():
            payload.setdefault(key, value)
        return payload

    def report(self):
        if not self.enabled:
            return
        print("TIMING  section                              calls      seconds")
        for name, rec in self._sections.items():
            print(f"TIMING  {name:<36} {rec['calls']:>6} {rec['seconds']:>12.3f}")
        stats = self._unet_stats()
        wall = self.wall_total_s()
        summed = self.section_sum_s()
        print(f"TIMING  {'section_sum_s':<36} {'':>6} {summed:>12.3f}")
        if wall is not None:
            print(f"TIMING  {'wall_total_s':<36} {'':>6} {wall:>12.3f}")
            print(f"TIMING  {'unaccounted_s':<36} {'':>6} {wall - summed:>12.3f}")
        for key in (
            "frames",
            "windows",
            "unet_calls",
            "unet_batch",
            "unet_ms_first_call",
            "unet_ms_per_call_median_excl_first",
            "unet_ms_per_output_frame",
        ):
            value = stats.get(key)
            if isinstance(value, float):
                print(f"TIMING  {key:<36} {value:>12.3f}")
            else:
                print(f"TIMING  {key:<36} {value}")


class NullTimer:
    """No-op timer. Same interface as StageTimer, no CUDA synchronization."""

    enabled = False

    def set_meta(self, **kwargs):
        return None

    def mark_wall_start(self):
        return None

    def mark_wall_end(self):
        return None

    def section(self, name, frames=None):
        return nullcontext()

    def wall_total_s(self):
        return None

    def section_sum_s(self):
        return 0.0

    def to_dict(self):
        return {}

    def report(self):
        return None
