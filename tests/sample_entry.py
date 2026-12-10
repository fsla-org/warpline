"""THE TIMING ENTRY OF `//tests:profiled_example`: an executor the example's bundle carries, called with a cell's data and the
entry's parameters in a session's worker. The example is only analysed, never run, so the executor builds no kernel."""


def build(cell, params):
    raise NotImplementedError("tests/sample@tile is an example the graph analyses; it launches nothing")
