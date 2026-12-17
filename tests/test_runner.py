"""Sanity checks for the Colab run helpers (CPU, no downloads)."""

import json
import os
import time

import pytest
import torch

from src import model as M
from src import runner as R
from src.finetune import save_checkpoint


@pytest.fixture(scope="module")
def keys6():
    model, _, _, _ = M.load_clip("ViT-B-16-quickgelu", pretrained=None)
    names = set(M.freeze_for_finetune(model, 6))
    return names, M.trainable_state_dict(model)


def test_expected_keys_match_real_model(keys6):
    names, _ = keys6
    assert R.expected_trainable_keys(6) == names
    assert len(names) == 72


def test_checkpoint_status_and_should_train(tmp_path, keys6):
    names, state = keys6
    p = tmp_path / "ck_seed1.pt"
    assert R.checkpoint_status(p, names) == (False, "missing")
    assert R.should_train(p, names) is True

    save_checkpoint(state, p)
    assert not (tmp_path / "ck_seed1.pt.tmp").exists()     # temp file renamed away
    assert R.checkpoint_status(p, names)[0] is True
    assert R.should_train(p, names) is False                 # valid: skip, file untouched
    assert p.exists()

    p.write_bytes(p.read_bytes()[:1000])                     # truncated, like a reset mid-save
    ok, reason = R.checkpoint_status(p, names)
    assert not ok and reason.startswith("unreadable")
    assert R.should_train(p, names) is True
    assert not p.exists() and (tmp_path / "ck_seed1.pt.invalid").exists()   # kept, not overwritten


def test_checkpoint_wrong_keys_or_nan(tmp_path, keys6):
    names, state = keys6
    p = tmp_path / "a.pt"
    torch.save({k: v for i, (k, v) in enumerate(state.items()) if i > 0}, p)
    assert "wrong tensors" in R.checkpoint_status(p, names)[1]
    bad = dict(state)
    k0 = next(iter(bad))
    bad[k0] = bad[k0].clone().fill_(float("nan"))
    torch.save(bad, p)
    assert "non-finite" in R.checkpoint_status(p, names)[1]


def test_sync_json_copies_missing_and_newer(tmp_path):
    src, dst = tmp_path / "drive", tmp_path / "repo"
    src.mkdir()
    (src / "a.json").write_text('{"x": 1}')
    (src / "b.txt").write_text("not json")
    assert R.sync_json(src, dst) == ["a.json"]
    assert R.sync_json(src, dst) == []                       # nothing new
    time.sleep(0.01)
    (src / "a.json").write_text('{"x": 2}')
    os.utime(src / "a.json", (time.time() + 5, time.time() + 5))
    assert R.sync_json(src, dst) == ["a.json"]
    assert json.loads((dst / "a.json").read_text()) == {"x": 2}


def test_run_raises_on_failure(capsys):
    R.run("echo hello")
    assert "hello" in capsys.readouterr().out
    with pytest.raises(RuntimeError):
        R.run("exit 3")


def test_section_runs_once_and_keeps_log(tmp_path, capsys):
    out = tmp_path / "result.json"
    calls = []

    def work():
        print("hello from work")
        out.write_text("{}")
        calls.append(1)

    logs = tmp_path / "logs"
    assert R.section("demo", [out], work, push=lambda: calls.append("push"), log_dir=logs) == "ran"
    assert calls == [1, "push"] and "hello from work" in (logs / "demo.txt").read_text()
    capsys.readouterr()
    assert R.section("demo", [out], work, log_dir=logs) == "skipped"
    shown = capsys.readouterr().out
    assert "Already completed" in shown and "hello from work" in shown and calls == [1, "push"]
    assert R.section("demo", [out], work, log_dir=logs, force=True) == "ran" and calls.count(1) == 2


def test_section_falls_back_to_show_and_globs(tmp_path, capsys):
    (tmp_path / "coverage_1.json").write_text("{}")
    shown = []
    r = R.section("cov", [tmp_path / "coverage_*.json"], lambda: 1 / 0, show=lambda: shown.append(1),
                  log_dir=tmp_path / "logs")
    assert r == "skipped" and shown == [1]
    assert not R.outputs_exist([tmp_path / "nothing_*.json"])
    assert R.status({"a": [tmp_path / "coverage_*.json"], "b": [tmp_path / "x.json"], "c": []}) == \
        {"a": True, "b": False, "c": False}
