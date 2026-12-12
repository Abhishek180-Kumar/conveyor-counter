"""pytest: the counter must get the synthetic scene right (count + belt speed + stop)."""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run(args):
    return subprocess.run([sys.executable] + args, cwd=ROOT, capture_output=True, text=True, check=True)


def test_count_and_speed(tmp_path):
    out = str(tmp_path / "o")
    _run(["tools/make_synthetic.py", "--out", str(tmp_path), "--name", "t", "--seed", "4"])
    _run(["run.py", "--video", str(tmp_path / "t.mp4"), "--calib", str(tmp_path / "t_calib.json"),
          "--out", out, "--no-video"])
    gt = json.load(open(tmp_path / "t_gt.json"))
    summary = json.load(open(os.path.join(out, "summary.json")))
    assert summary["total_count"] == gt["total_count"]
    ev = _run(["tools/evaluate.py", "--gt", str(tmp_path / "t_gt.json"), "--out", out]).stdout
    mae = float(ev.split("mean abs error = ")[1].split(" cm/s")[0])
    assert mae < 1.5
