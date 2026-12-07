from __future__ import annotations

import numpy as np

from core.exercises.base import ExercisePlugin, register


@register("squat")
class SquatPlugin(ExercisePlugin):
    def metrics(self, landmarks, angles, bar):
        out = super().metrics(landmarks, angles, bar)
        if "knee" in landmarks and "toe" in landmarks:
            out["knee_past_toe_m"] = landmarks["knee"][:, 0] - landmarks["toe"][:, 0]   # + = 무릎이 발끝 앞
        if "hip" in landmarks and "knee" in landmarks:
            out["hip_below_knee_m"] = landmarks["knee"][:, 1] - landmarks["hip"][:, 1]  # + = 패러렐보다 깊음
        return out


@register("deadlift")
class DeadliftPlugin(ExercisePlugin):
    def metrics(self, landmarks, angles, bar):
        out = super().metrics(landmarks, angles, bar)
        if "shoulder" in landmarks:
            out["shoulder_ahead_of_bar_m"] = landmarks["shoulder"][:, 0] - bar[:, 0]
        return out


@register("bench")
class BenchPlugin(ExercisePlugin):
    def metrics(self, landmarks, angles, bar):
        out: dict = {}
        if "shoulder" in landmarks:
            out["bar_from_shoulder_x_m"] = bar[:, 0] - landmarks["shoulder"][:, 0]      # + = 발 쪽
        if "elbow" in landmarks and "wrist" in landmarks:
            v = landmarks["wrist"] - landmarks["elbow"]
            out["forearm_from_vertical_deg"] = np.degrees(np.arctan2(v[:, 0], v[:, 1]))
        return out


@register("row")
class RowPlugin(ExercisePlugin):
    def metrics(self, landmarks, angles, bar):
        out = super().metrics(landmarks, angles, bar)
        if "shoulder" in landmarks:
            out["bar_from_shoulder_x_m"] = bar[:, 0] - landmarks["shoulder"][:, 0]
        return out


@register("ohp")
class OhpPlugin(ExercisePlugin):
    def metrics(self, landmarks, angles, bar):
        out = super().metrics(landmarks, angles, bar)
        if "shoulder" in landmarks:
            out["bar_from_shoulder_x_m"] = bar[:, 0] - landmarks["shoulder"][:, 0]
        return out
