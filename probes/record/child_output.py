"""A PROBE PROCESS'S OUTPUT, READ AS IT IS WRITTEN (`record_card.py`'s `fact` lines, `diagnose.py`'s `case` lines): the runners
send a probe's standard output and error to a file, never a pipe a dead child could hold and never the action's own streams,
and read it by `os.pread` at an offset of their own, so the child's file offset, which it shares with the runner's descriptor,
is never moved under its writes. Standard library alone."""
from __future__ import annotations

import os
import sys


class Lines:
    """The complete lines a child process has written to `file` (opened by the runner, given as the child's output) since the
    last read; a partial last line is kept for the next read, and returned by a `final` read (the child ended or was
    stopped). Each read's text is echoed to `echo` (the runner's standard error: the action's log)."""

    def __init__(self, file, echo=sys.stderr):
        self.file, self.echo, self.at, self.rest = file, echo, 0, b""

    def read(self, final: bool = False) -> list[str]:
        data = [self.rest]
        while True:
            chunk = os.pread(self.file.fileno(), 1 << 20, self.at)
            if not chunk:
                break
            self.at += len(chunk)
            data.append(chunk)
        text = b"".join(data)
        cut = len(text) if final else text.rfind(b"\n") + 1
        self.rest, done = text[cut:], text[:cut].decode(errors="replace")
        if done and self.echo is not None:
            self.echo.write(done)
            self.echo.flush()
        return done.splitlines()

    def tail(self, size: int = 2000) -> str:
        """The file's last `size` bytes, whatever was read (a process's end, for its log)."""
        end = os.fstat(self.file.fileno()).st_size
        return os.pread(self.file.fileno(), size, max(0, end - size)).decode(errors="replace")
