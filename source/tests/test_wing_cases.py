"""3D case ownership. Tk checks run with xvfb-run on headless Linux."""
from unittest.mock import patch

import pytest

from aero2d import wing_cases


def test_remember_parent(tmp_path):
    settings = tmp_path/"settings.json"
    assert wing_cases.load(settings) is None
    wing_cases.save(settings,tmp_path)
    assert wing_cases.load(settings)==tmp_path
    settings.write_text("{",encoding="utf-8")
    assert wing_cases.load(settings) is None
    with pytest.raises(FileNotFoundError):
        wing_cases.validate(tmp_path/"gone")
    for name in ("bad folder","кейс"):
        folder = tmp_path/name
        folder.mkdir()
        with pytest.raises(ValueError):
            wing_cases.validate(folder)


@pytest.fixture
def window(tmp_path):
    tk = pytest.importorskip("tkinter")
    from aero2d.gui_wing import WingWindow
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    root.withdraw()
    root.SETTINGS = str(tmp_path/"settings.json")
    win = WingWindow(root)
    try:
        yield win
    finally:
        win.destroy()
        root.destroy()


def checked(win,folder,kind="cblock"):
    win.previous_model = win.view.model
    win.folder = win.case = folder
    win.grid_kind = kind
    win.metrics = "checked"
    win.refresh()
    button = next(b for b,_,_ in win.buttons if b["text"]=="Рассчитать")
    assert button["state"]=="normal"
    return button


def test_stale_case(window,tmp_path):
    win = window
    for key in ("span_count","cb_rows","cb_first","cb_growth","mode"):
        button = checked(win,tmp_path)
        win.values["near"].set("0.04")
        assert win.case==tmp_path
        if key=="mode":
            win.cb_choice.current(0)
            win.mode_changed()
            assert win.case==tmp_path
            win.cb_choice.current(3)
            win.mode_changed()
        else:
            win.values[key].set("12")
        assert win.folder is win.case is None
        assert button["state"]=="disabled"
        assert "Параметры изменились, перестройте сетку" in win.check_text["text"]
        with patch("aero2d.gui_wing.foam.solve") as solve:
            win.solve()
            solve.assert_not_called()
    button = checked(win,tmp_path,"gmsh")
    win.values["cb_rows"].set("9")
    assert win.case==tmp_path
    win.values["growth"].set("1.1")
    assert win.case is win.folder is None and button["state"]=="disabled"


def test_cancel_invalid_and_late_check(window,tmp_path):
    win = window
    button = checked(win,tmp_path)
    with patch("aero2d.gui_wing.filedialog.askdirectory",return_value=""):
        win.choose_root()
    assert win.case is win.folder is None and button["state"]=="disabled"
    checked(win,tmp_path)
    with patch.object(win,"run") as run:
        win.check_mesh()
        finish = run.call_args.args[1]
    win.values["span_count"].set("30")
    finish((True,"Mesh OK."))
    assert win.case is win.folder is None and button["state"]=="disabled"
    checked(win,tmp_path)
    win.case_root = tmp_path/"missing"
    with patch("aero2d.gui_wing.messagebox.askretrycancel",return_value=False) as prompt:
        win.demo_cblock()
        prompt.assert_called_once()
    assert win.case is win.folder is None and button["state"]=="disabled"


def test_failed_naca_rebuild_does_not_restore_case(window,tmp_path):
    win = window
    button = checked(win,tmp_path)
    win.case_root = tmp_path
    with patch("aero2d.gui_wing.wing_cases.validate",return_value=tmp_path), \
         patch("aero2d.gui_wing.filedialog.askdirectory",side_effect=AssertionError), \
         patch("aero2d.wing_cblock.demo",side_effect=ValueError("test generation failure")):
        win.demo_cblock()
        assert win.case is win.folder is None and button["state"]=="disabled"
        callback,value = win.events.get(timeout=5)
        assert "test generation failure" in value
        win.events.put((callback,value))
        win.after_cancel(win.poll_id)
        win.poll()
    assert not win.busy and win.case is win.folder is None
    assert button["state"]=="disabled"


def test_failed_map_cannot_grant_or_revoke_check(window,tmp_path):
    win = window
    button = checked(win,tmp_path)
    for case in (tmp_path,None):
        win.case = case
        with patch.object(win,"run") as run:
            win.map_on.set(True)
            win.toggle_map()
            read,finish = run.call_args.args
            finish(read())
        win.refresh()
        assert win.case==case
        assert button["state"]==("normal" if case else "disabled")
        assert "Нет polyMesh" in win.map_info["text"]
        assert not win.map_on.get()


def test_change_builder_blocks_calculation(window, tmp_path):
    button = checked(window, tmp_path)
    window.builder.current(1)
    window.choose_builder()
    assert window.case is window.folder is None
    assert button["state"] == "disabled"
