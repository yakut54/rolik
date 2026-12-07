"""Таймлайн: длительность сцен берётся из реальной длины озвучки,
а склейки попадают на удар музыкального пульса."""
import bisect
import math

from .voice import SR


class Timeline:
    def __init__(self, scenes, endcard_start, endcard, fps):
        self.scenes = scenes            # [{scene, start, dur, voice_at, voice_len}]
        self.endcard_start = endcard_start
        self.total = endcard_start + endcard
        self.fps = fps
        self.starts = [s["start"] for s in scenes]

    def index_at(self, t):
        return max(bisect.bisect_right(self.starts, t) - 1, 0)

    @property
    def frames(self):
        return int(round(self.total * self.fps))


def build(cfg, lines):
    """Сцена держится ровно столько, сколько говорит голос (плюс запас), но не меньше минимума."""
    tm = cfg["timing"]
    step = 60.0 / cfg["music"]["bpm"] / 2      # восьмая: в треке удары стоят на каждой восьмой
    offset = cfg["music"]["beat_offset"]

    def snap(x):
        """Ближайшая восьмая начиная с x."""
        k = math.ceil((x - offset) / step - 1e-6)
        return offset + k * step

    scenes, start = [], 0.0
    for i, (scene, y) in enumerate(zip(cfg["scenes"], lines)):
        voice_in = tm["hook_voice_in"] if i == 0 else tm["voice_in"]
        min_dur = tm["hook_min"] if i == 0 else tm["scene_min"]
        voice_len = len(y) / SR
        need = voice_in + voice_len + tm["gap"]
        scenes.append({"scene": scene, "start": start, "voice_at": start + voice_in,
                       "voice_len": voice_len})
        start = snap(start + max(need, min_dur))

    last = scenes[-1]
    endcard_start = snap(last["voice_at"] + last["voice_len"] + tm["pre_endcard"])
    for i, s in enumerate(scenes):
        s["dur"] = (scenes[i + 1]["start"] if i + 1 < len(scenes) else endcard_start) - s["start"]
    return Timeline(scenes, endcard_start, tm["endcard"], cfg["output"]["fps"])
