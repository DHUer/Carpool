"""Recompute analyses from measurements in a temporary copy, without inference."""
from contextlib import redirect_stdout
import csv
import io
from pathlib import Path
import runpy
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np


def run(script, *args, save=None):
    argv = sys.argv
    sys.argv = [script+".py", *map(str, args)]
    stream = io.StringIO()
    try:
        with redirect_stdout(stream):
            runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        sys.argv = argv
    if save:
        save.write_text(stream.getvalue(), encoding="utf-8", newline="\n")
    print("passed", script, *(p.name for p in args))


def compare(reference, rebuilt):
    def rows(p):
        with p.open(newline="") as f:
            return list(csv.reader(f))
    for x, y in zip(rows(reference), rows(rebuilt), strict=True):
        for a, b in zip(x, y, strict=True):
            if a != b:
                np.testing.assert_allclose(float(a), float(b), rtol=1e-8, atol=1e-10)


def verify(target, regenerate=False):
    assert target in ("mac", "rtx5080") and not (target == "mac" and regenerate)
    with TemporaryDirectory() as tmp:
        def study(name):
            base = Path("results")/name
            if regenerate:
                return base
            return shutil.copytree(base, Path(tmp)/name)

        def check(root, *names):
            if not regenerate:
                for f in names:
                    compare(Path("results")/root.name/f, root/f)

        squad, large = [study(f"squad-{s}{target}") for s in ("", "3b-")]
        for root in (squad, large):
            run("qa_report", root)
            run("pooled_report", root, save=root/"pooled.txt")
            run("round_report", root, save=root/"round.txt")
            run("rank_loss", root)
            check(root, "summary.csv", "rank.csv")
        run("model_report", squad, large, save=large/"comparison.txt")
        run("context_report", squad)
        check(squad, "context.csv")
        for name in ("storage", "serve"):
            path = study(f"{name}-{target}")
            run(name+"_report", path, squad)
            check(path, "summary.csv")
        lengths = study(f"lengths-{target}")
        run("lengths_report", lengths, save=lengths/"report.txt")
        check(lengths, "summary.csv")
        small, big = [study(f"positions-{s}{target}") for s in ("", "3b-")]
        for path, tag in [(small, ""), (big, "3b-")]:
            run("positions_report", path, save=path/"report.txt")
            check(path, "summary.csv")
            gap = study(f"gap-{tag}{target}")
            run("gap_report", gap, path, save=gap/"report.txt")
            check(gap, "summary.csv")
        run("position_compare", small, big, save=big/"comparison.txt")
        placement = study(f"placement-{target}")
        run("placement_report", placement, small, save=placement/"report.txt")
        check(placement, "summary.csv")
        if target == "rtx5080":
            root = study(target)
            for script in ("analyze", "controls", "predict", "popularity"):
                run(script, root)
            check(root, "replay.csv", "predict.csv", "popularity.csv")
            for path in (root, root/"fixed"):
                run("summary", path, save=path/"summary.txt")
                run("dispatch", path)
            check(root, "dispatch.csv", "fixed/dispatch.csv")
            run("compare", Path("results/mac-full"), root/"fixed", save=root/"comparison.csv")
            check(root, "comparison.csv")
            run("device_report", save=root/"devices.txt")
            pinned = study("pinned-7b-rtx5080")
            run("pinned_report", pinned, save=pinned/"report.txt")
            run("link_report", pinned, save=pinned/"link.txt")
            run("counters_report", pinned, save=pinned/"counts.txt")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require Python assertions")
    if sys.argv[1:] == ["--regenerate"]:
        verify("rtx5080", True)
    else:
        for target in sys.argv[1:] or ["mac", "rtx5080"]:
            verify(target)
