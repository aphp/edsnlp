import multiprocessing
import sys
import types

import pytest

from edsnlp.processing.multiprocessing import get_multiprocessing_context

no_fork = pytest.mark.skipif(
    sys.platform == "win32" or "fork" not in multiprocessing.get_all_start_methods(),
    reason="fork start method is not available",
)


def fake_main(monkeypatch, file=None):
    main = types.ModuleType("__main__")
    if file is not None:
        main.__file__ = file
    monkeypatch.setitem(sys.modules, "__main__", main)


@no_fork
def test_interactive_session_falls_back_to_fork(monkeypatch):
    """A notebook or REPL has no main module file, so spawn cannot import it."""
    fake_main(monkeypatch)
    with pytest.warns(UserWarning, match="falling back to 'fork'"):
        context = get_multiprocessing_context(True, None)
    assert context.get_start_method() == "fork"


def test_script_keeps_spawn_for_torch_pipes(monkeypatch):
    fake_main(monkeypatch, file="/tmp/script.py")
    context = get_multiprocessing_context(True, None)
    assert context.get_start_method() == "spawn"


def test_explicit_start_method_is_respected(monkeypatch):
    fake_main(monkeypatch)
    context = get_multiprocessing_context(True, "spawn")
    assert context.get_start_method() == "spawn"
