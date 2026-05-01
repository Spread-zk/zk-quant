import json

import pandas as pd

from zkquant_v2.research import build_run_manifest, frame_fingerprint, write_run_manifest


def test_experiment_registry_writes_json_manifest(tmp_path):
    frame = pd.DataFrame({"feature": [1.0, 2.0], "y_net": [0.01, -0.02]})
    fingerprint = frame_fingerprint(frame)
    manifest = build_run_manifest(
        run_name="unit",
        command=["zkquant_v2", "unit"],
        config={"callable": lambda: None},
        metrics={"score": float("nan")},
        artifacts={"x": "x.csv"},
        data_fingerprint=fingerprint,
    )

    path = write_run_manifest(tmp_path, manifest)
    payload = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))

    assert path.endswith("run_manifest.json")
    assert payload["run_name"] == "unit"
    assert payload["metrics"]["score"] is None
    assert payload["data_fingerprint"]["rows"] == 2
