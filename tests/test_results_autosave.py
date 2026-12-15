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
    """Keep handles for App._write_session's background writers."""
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


def test_load_error_does_not_finish_the_rans_job_or_discard_checkpoint():
    pending = (None, (polar("Готовый угол"),))
    errors = []
    app = SimpleNamespace(
        q=queue.Queue(), status=SimpleNamespace(set=lambda _: None),
        _rans_job_active=True, _last_rans_checkpoint=pending,
        show_error=lambda *args: errors.append(args),
    )
    app.q.put(("load_error", "Повреждённый файл", "traceback"))
    gui.App._poll(app, reschedule=False)
    assert app._rans_job_active
    assert app._last_rans_checkpoint is pending
    assert errors == [("Открытие расчётов", "Повреждённый файл", "traceback")]


def test_manual_save_takes_snapshot_after_file_dialog(monkeypatch, tmp_path):
    earlier, latest = polar("Прежний"), polar("С новым углом")
    pending = [earlier]
    writes = []
    app = SimpleNamespace(status=SimpleNamespace(set=lambda _: None),
                          _session_polars=lambda: list(pending),
                          _write_session=lambda path, polars, _: writes.append(polars))

    def choose_path(**_):
        pending[:] = [latest]
        return str(tmp_path / "autosave.a2d")

    monkeypatch.setattr(gui.filedialog, "asksaveasfilename", choose_path)
    gui.App.save_session(app)
    assert len(writes) == 1 and writes[0][0] is latest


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
        gui.App._write_session(app, path, [p], "old")
        assert first_entered.wait(timeout=3.0), "the old autosave never started"
        # The first snapshot already exists; changing p must not change its name.
        p.label = "Переименованный расчёт"
        gui.App._write_session(app, path, [p], "renamed")
        if delete_all:
            gui.App._write_session(app, path, [], "empty")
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


def test_queued_manual_saves_to_distinct_paths_both_persist(tmp_path, monkeypatch, save_threads):
    """A pending save to another path stays in the queue."""
    path_a, path_b = str(tmp_path / "before.a2d"), str(tmp_path / "renamed.a2d")
    app = SimpleNamespace(AUTOSAVE=str(tmp_path / "autosave.a2d"), q=queue.Queue())
    first_entered, release_first = threading.Event(), threading.Event()
    original_save = core.save_session

    def controlled_save(polars, path, **kwargs):
        if path == path_a:
            first_entered.set()
            assert release_first.wait(timeout=3.0)
        return original_save(polars, path, **kwargs)

    monkeypatch.setattr(core, "save_session", controlled_save)
    p = polar("До переименования")
    try:
        gui.App._write_session(app, path_a, [p], "manual A")
        assert first_entered.wait(timeout=3.0)
        p.label = "После переименования"
        gui.App._write_session(app, path_b, [p], "manual B")
    finally:
        release_first.set()
    join_writers(save_threads)

    before, after = core.load_session(path_a), core.load_session(path_b)
    assert [p.label for p in before] == ["До переименования"]
    assert [p.label for p in after] == ["После переименования"]
    np.testing.assert_array_equal(before[0].field_ctx["states"][0], after[0].field_ctx["states"][0])
    messages = assert_no_write_errors(app)
    assert {text for _, text in messages} == {"manual A", "manual B"}
    assert not Path(path_a + ".tmp").exists() and not Path(path_b + ".tmp").exists()


def test_angle_checkpoints_coalesce_and_latest_drains_on_exit(tmp_path, monkeypatch, save_threads):
    path = str(tmp_path / "autosave.a2d")
    visible = polar("Таблица")
    app = SimpleNamespace(AUTOSAVE=path, q=queue.Queue(), polars=[visible])
    app._write_session = gui.App._write_session.__get__(app)
    first_entered, release_first = threading.Event(), threading.Event()
    original_save = core.save_session
    written = []

    def controlled_save(polars, path, *, snapshot):
        written.append(snapshot[0].label)
        if len(written) == 1:
            first_entered.set()
            assert release_first.wait(timeout=3.0)
        return original_save(polars, path, snapshot=snapshot)

    monkeypatch.setattr(core, "save_session", controlled_save)
    try:
        gui.App._autosave_snapshot(app, [polar("Угол 0")])
        assert first_entered.wait(timeout=3.0)
        for angle in range(1, 21):
            gui.App._autosave_snapshot(app, [polar(f"Угол {angle}")])
        assert len(save_threads) == 1
        assert not save_threads[0].daemon
        assert len(app._save_pending) == 1
    finally:
        release_first.set()
    join_writers(save_threads)

    assert written == ["Угол 0", "Угол 20"]
    assert [p.label for p in core.load_session(path)] == ["Угол 20"]
    assert app.polars == [visible] and app.q.empty()
