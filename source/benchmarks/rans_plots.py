"""Measure Tk rendering alone by replaying the same recorded steady point."""
import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter

from benchmarks.rans_gmres_point import run


def replay(app, messages, live):
    app.res_live_plots.set(live)
    app._begin_live_res()
    app.update()
    updates = draws = 0
    start = perf_counter()
    for message in messages:
        if "res" in message:
            updates += 1
        # Same draw opportunities in every run, independent of host speed.
        stamp = monotonic() - (2 if updates % 10 == 0 else 0)
        app._res_drawn = stamp
        app._on_iter(message)
        app.update_idletasks()
        draws += int(app._res_drawn != stamp)
    return dict(seconds=perf_counter()-start, updates=updates, draws=draws)


def measure(point):
    messages = []
    result = run(point, 60, capture=messages)
    from aero2d.gui import App
    with TemporaryDirectory() as temp:
        App.SETTINGS = str(Path(temp) / "settings.json")
        App.AUTOSAVE = str(Path(temp) / "autosave.a2d")
        app = App()
        try:
            app.nb.select(app.t_res_frame)
            app.update()
            if not app.t_res_frame.winfo_viewable():
                raise RuntimeError("The residual tab must be visible")
            replay(app, messages, True)
            times = {"on": [], "off": []}
            for enabled in (False, True, True, False, False, True):
                times["on" if enabled else "off"].append(replay(app, messages, enabled))
        finally:
            app.destroy()
    return dict(input_sha256=result["input_sha256"], outcome=result["outcome"], measurements=times,
                median_seconds={k: median(x["seconds"] for x in v) for k, v in times.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="file from benchmarks.rans_gmres_point --prepare")
    print(json.dumps(measure(parser.parse_args().case), indent=2))
