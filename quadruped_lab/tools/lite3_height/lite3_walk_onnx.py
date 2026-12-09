# Copyright (c) 2026-2027 zh
"""将键盘输入转换为平移和转向指令。"""
DIRECTION_KEYS = frozenset("wasdqe")
SPEED_KEYS = {"speed_up": 1, "speed_down": -1}
SPEED_ALIASES = {
    "plus": "speed_up", "equal": "speed_up", "kp_add": "speed_up", "i": "speed_up",
    "minus": "speed_down", "underscore": "speed_down", "kp_subtract": "speed_down", "k": "speed_down",
}
SPEED_MIN, SPEED_MAX = .1, 1.2
LATERAL_SPEED = .25
TURN_RATE = .45


def manual_command(keys, speed):
    return (
        speed * (int("w" in keys) - int("s" in keys)),
        LATERAL_SPEED * (int("a" in keys) - int("d" in keys)),
        TURN_RATE * (int("q" in keys) - int("e" in keys)),
    )


def change_speed(speed, direction):
    return round(min(SPEED_MAX, max(SPEED_MIN, speed + .1 * direction)), 2)


class KeyboardInput:
    def __init__(self, root, speed, refresh):
        self.root, self.speed, self.refresh = root, speed, refresh
        self.pressed, self.directions, self.release_jobs = set(), set(), {}
        self.actions = []
        self.paused = False
        root.bind("<KeyPress>", self.press)
        root.bind("<KeyRelease>", self.release)
        root.bind("<FocusOut>", self.stop)
        root.bind("<Unmap>", self.stop)

    @property
    def command(self):
        return manual_command(self.directions, self.speed)

    def stop(self, _event=None):
        for job in self.release_jobs.values():
            self.root.after_cancel(job)
        self.release_jobs.clear()
        self.pressed.clear()
        self.directions.clear()
        self.refresh()

    def clear_motion(self):
        # 暂停和重置时，仍按住的键需先松开再重新按下。
        self.directions.clear()
        self.refresh()

    def adjust_speed(self, direction):
        updated = change_speed(self.speed, direction)
        if updated != self.speed:
            self.speed = updated
            print(f"Keyboard walk speed: {self.speed:.2f} m/s", flush=True)
        self.refresh()

    def event_key(self, event):
        key = event.keysym.lower()
        character = getattr(event, "char", "")
        if character in ("+", "="):
            return "speed_up"
        if character in ("-", "_"):
            return "speed_down"
        return SPEED_ALIASES.get(key, key)

    def press(self, event):
        key = self.event_key(event)
        if key in self.release_jobs:
            self.root.after_cancel(self.release_jobs.pop(key))
        if key in self.pressed:
            return
        if key not in DIRECTION_KEYS and key not in SPEED_KEYS and key not in ("space", "r"):
            return
        self.pressed.add(key)
        if key in SPEED_KEYS:
            self.adjust_speed(SPEED_KEYS[key])
            return
        if key == "space":
            self.actions.append("TOGGLE_PAUSE")
        elif key == "r":
            self.actions.append("RESET")
        elif key in DIRECTION_KEYS and not self.paused:
            self.directions.add(key)
        self.refresh()

    def release(self, event):
        key = self.event_key(event)
        if key in self.pressed and key not in self.release_jobs:
            self.release_jobs[key] = self.root.after_idle(self.finish_release, key)

    def finish_release(self, key):
        self.release_jobs.pop(key, None)
        self.pressed.discard(key)
        self.directions.discard(key)
        self.refresh()
