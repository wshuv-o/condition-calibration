import json
from pathlib import Path
from pipeline.paths import RESULTS

SETS = ("R1", "basic", "catch22", "tsfel", "tsfresh", "seglearn", "minirocket")


def result(ds):
    r = json.load(open(RESULTS / ds / "result.json", encoding="utf-8"))
    extra = RESULTS / "seglearn_benchmark.json"
    if extra.exists():
        sg = json.load(open(extra, encoding="utf-8")).get(ds, {})
        for kind, v in sg.items():
            r[kind]["random_ba"]["seglearn"] = v["random_ba"]
            r[kind]["grouped"]["seglearn"] = v["grouped"]
    return r
