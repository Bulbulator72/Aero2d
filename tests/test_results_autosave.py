"""Latest result edits must survive queued background autosaves.

No Tk root or CFD is needed: these tests use real session snapshots and files.
"""
from pathlib import Path
import queue
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from aero2d import core, gui


@pytest.fixture
def save_threads(monkeypatch):
    """Keep handles for App._write_session's otherwise anonymous daemon jobs."""
    original_thread = gui.threading.Thread
    threads = []

    def tracked_thread(*args, **kwargs):
        thread = original_thread(*args, **kwargs)
        threads.append(thread)
        return thread

    monkeypatch.setattr(gui.threading, "Thread", tracked_thread)
    yield threads
    for thread in threads:
        thread.join(timeout=3.0)
    assert not any(thread.is_alive() for thread in threads), "a session writer did not finish"


def polar(label):
    return core.Polar(
        label, "rans", .15,
        np.array([0.]), np.array([.5]), np.array([.02]), np.array([-.01]),
        np.array([True]), re=1e6,
        field_ctx=dict(method="rans", alpha=np.array([0.]),
                       states=[np.arange(12., dtype=float).reshape(2, 6) + 1],
                       history=[None]),
    )


def join_writers(threads):
    for thread in threads:
        thread.join(timeout=3.0)
    assert not any(thread.is_alive() for thread in threads)


def assert_no_write_errors(app):
    messages = []
    while not app.q.empty():
        messages.append(app.q.get_nowait())
    assert all(kind == "saved" and "Не удалось" not in text for kind, text in messages), messages
    return messages


@pytest.mark.parametrize("delete_all", [False, True], ids=["rename", "rename_then_delete_all"])
def test_busy_autosave_keeps_latest_result_edit(tmp_path, monkeypatch, save_threads, delete_all):
    """A running old save must not drop the rename or resurrect deleted results."""
    path = str(tmp_path / "autosave.a2d")
    app = SimpleNamespace(AUTOSAVE=path, q=queue.Queue())
    original_save = core.save_session
    first_entered = threading.Event()
    release_first = threading.Event()
    writes = []

    def controlled_save(*args, **kwargs):
        labels = [p.label for p in kwargs["snapshot"]]
        writes.append(labels)
        if len(writes) == 1:
            first_entered.set()
            assert release_first.wait(timeout=3.0), "test did not release the first writer"
        return original_save(*args, **kwargs)

    monkeypatch.setattr(core, "save_session", controlled_save)
    p = polar("Исходное имя")
    try:
        gui.App._write_session(app, path, [p], "old", quiet=True)
        assert first_entered.wait(timeout=3.0), "the old autosave never started"
        # The first snapshot already exists; changing p must not change its name.
        p.label = "Переименованный расчёт"
        gui.App._write_session(app, path, [p], "renamed", quiet=True)
        if delete_all:
            gui.App._write_session(app, path, [], "empty", quiet=True)
    finally:
        release_first.set()
    join_writers(save_threads)

    loaded = core.load_session(path)
    expected = [] if delete_all else ["Переименованный расчёт"]
    assert [p.label for p in loaded] == expected
    # Revision 2 is stale if deletion (revision 3) was queued behind it.
    assert writes == [["Исходное имя"], expected]
    if loaded:
        np.testing.assert_array_equal(loaded[0].field_ctx["states"][0], p.field_ctx["states"][0])
    messages = assert_no_write_errors(app)
    assert [text for _, text in messages] == ["old", "empty" if delete_all else "renamed"]
    assert not Path(path + ".tmp").exists()


def test_queued_manual_saves_to_distinct_paths_both_persist(tmp_path, save_threads):
    """Per-path revisions must not cancel another explicitly requested save."""
    path_a, path_b = str(tmp_path / "before.a2d"), str(tmp_path / "renamed.a2d")
    lock = threading.Lock()
    app = SimpleNamespace(AUTOSAVE=str(tmp_path / "autosave.a2d"), q=queue.Queue(), _save_lock=lock)
    p = polar("До переименования")
    # Hold the lock until both jobs are queued, so neither can pass its revision
    # gate early. A single global revision counter would lose one of these jobs.
    lock.acquire()
    try:
        gui.App._write_session(app, path_a, [p], "manual A")
        p.label = "После переименования"
        gui.App._write_session(app, path_b, [p], "manual B")
    finally:
        lock.release()
    join_writers(save_threads)

    before, after = core.load_session(path_a), core.load_session(path_b)
    assert [p.label for p in before] == ["До переименования"]
    assert [p.label for p in after] == ["После переименования"]
    np.testing.assert_array_equal(before[0].field_ctx["states"][0], after[0].field_ctx["states"][0])
    messages = assert_no_write_errors(app)
    assert {text for _, text in messages} == {"manual A", "manual B"}
    assert not Path(path_a + ".tmp").exists() and not Path(path_b + ".tmp").exists()
