from collections import deque


class LogWatcher:
    @staticmethod
    def tail(filepath, line_count):
        with open(filepath, "r", encoding="utf-8", errors="replace") as handle:
            return list(deque(handle, maxlen=line_count))
