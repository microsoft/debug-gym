import json
from dataclasses import asdict, replace
from queue import Queue

import pytest

from debug_gym.agents.utils import load_config
from debug_gym.logger import DebugGymLogger, TaskProgress, status_json_path
from scripts import run


@pytest.mark.parametrize(
    "status, flags",
    [("resolved", []), ("unresolved", []), ("resolved", ["--force-failed"])],
)
def test_run_agent_skips_completed_tasks(tmp_path, monkeypatch, status, flags):
    _, args = load_config(flags)
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    previous = TaskProgress("task", 3, 10, 1, 2, status, str(task_dir))
    status_json_path(task_dir, "task").write_text(json.dumps(asdict(previous)))

    updates = Queue()
    monkeypatch.setattr(DebugGymLogger, "PROGRESS_QUEUE", updates)

    def unexpected_env(*args):
        pytest.fail("A skipped task should not start an environment")

    monkeypatch.setattr(run, "create_env", unexpected_env)
    run.run_agent(args, "task", {}, {"output_path": tmp_path})

    assert updates.get_nowait() == replace(previous, status=f"skip-{status}")
    assert updates.empty()
