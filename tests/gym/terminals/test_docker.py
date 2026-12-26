import os
import time
from unittest.mock import Mock, patch

import docker
import pytest
from docker import errors as docker_errors

from debug_gym.gym.terminals import select_terminal
from debug_gym.gym.terminals.docker import DockerTerminal
from debug_gym.gym.terminals.shell_session import DEFAULT_PS1
from debug_gym.gym.terminals.terminal import (
    DISABLE_ECHO_COMMAND,
    UnrecoverableTerminalError,
)


@pytest.mark.parametrize(
    "host",
    [
        {"PATH": "/host/bin"},
        {
            "PATH": "/host/bin",
            "DOCKER_HOST": "tcp://docker.example:2376",
            "DOCKER_TLS_VERIFY": "1",
            "DOCKER_CERT_PATH": "/host/certs",
        },
    ],
)
def test_shell_session_uses_host_docker_settings(monkeypatch, host):
    terminal = DockerTerminal(
        env_vars={"PATH": "/container/bin", "DOCKER_HOST": "unix:///container.sock"}
    )
    monkeypatch.setattr(terminal, "setup_container", lambda: Mock(status="running"))
    container_env = terminal.env_vars.copy()

    with patch.dict(os.environ, {**host, "UNRELATED_HOST_VAR": "ignored"}, clear=True):
        session = terminal.new_shell_session()

    assert session.env_vars == {"PS1": DEFAULT_PS1, **host}
    assert terminal.env_vars == container_env


@pytest.if_docker_running
def test_docker_terminal_init():
    terminal = DockerTerminal(base_image="ubuntu:latest")
    assert terminal.session_commands == []
    assert terminal.env_vars == {
        "NO_COLOR": "1",
        "PS1": DEFAULT_PS1,
        "PYTHONSTARTUP": "",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    assert os.path.basename(terminal.working_dir).startswith("Terminal-")
    assert terminal.base_image == "ubuntu:latest"
    assert terminal.container is not None
    assert terminal.container.status == "running"


@pytest.if_docker_running
def test_docker_terminal_init_with_params(tmp_path):
    working_dir = str(tmp_path)
    session_commands = ["mkdir new_dir"]
    env_vars = {"ENV_VAR": "value"}
    base_image = "ubuntu:24.04"
    terminal = DockerTerminal(
        working_dir=working_dir,
        session_commands=session_commands,
        env_vars=env_vars,
        base_image=base_image,
    )
    assert terminal.working_dir == working_dir
    assert terminal.session_commands == session_commands
    assert terminal.env_vars == env_vars | {"NO_COLOR": "1", "PS1": DEFAULT_PS1}
    assert terminal.base_image == base_image
    assert terminal.container.status == "running"

    _, output = terminal.run("pwd", timeout=1)
    assert output == working_dir

    _, output = terminal.run("ls -l", timeout=1)
    assert "new_dir" in output


@pytest.if_docker_running
@pytest.mark.parametrize(
    "command",
    [
        "export ENV_VAR=value && mkdir test && ls",
        ["export ENV_VAR=value", "mkdir test", "ls"],
    ],
)
def test_docker_terminal_run(tmp_path, command):
    working_dir = str(tmp_path)
    docker_terminal = DockerTerminal(
        working_dir=working_dir, base_image="ubuntu:latest"
    )
    success, output = docker_terminal.run(command, timeout=1)
    assert output == "test"
    assert success is True

    success, output = docker_terminal.run("echo $ENV_VAR", timeout=1)
    assert "value" not in output
    assert success is True
    success, output = docker_terminal.run("ls", timeout=1)
    assert "test" in output
    assert success is True


@pytest.if_docker_running
def test_terminal_multiple_session_commands(tmp_path):
    working_dir = str(tmp_path)
    session_commands = ["echo 'Hello'", "echo 'World'"]
    terminal = DockerTerminal(working_dir, session_commands, base_image="ubuntu:latest")
    status, output = terminal.run("pwd", timeout=1)
    assert status
    assert output == f"Hello\nWorld\n{working_dir}"


@pytest.if_is_linux
@pytest.if_docker_running
def test_docker_terminal_session(tmp_path):
    # same as test_terminal_session but with DockerTerminal
    working_dir = str(tmp_path)
    command = "echo Hello World"
    terminal = DockerTerminal(working_dir=working_dir, base_image="ubuntu:latest")
    assert not terminal.sessions

    session = terminal.new_shell_session()
    assert len(terminal.sessions) == 1
    output = session.run(command, timeout=1)
    assert output == f"{DISABLE_ECHO_COMMAND}Hello World"

    output = session.start()
    session.run("export TEST_VAR='FooBar'", timeout=1)
    assert output == f"{DISABLE_ECHO_COMMAND}"

    output = session.run("pwd", timeout=1)
    assert output == working_dir
    output = session.run("echo $TEST_VAR", timeout=1)
    assert output == "FooBar"

    terminal.close_shell_session(session)
    assert not terminal.sessions


@pytest.if_docker_running
def test_terminal_sudo_command(tmp_path):
    working_dir = str(tmp_path)
    terminal = DockerTerminal(working_dir=working_dir, base_image="ubuntu:latest")
    success, output = terminal.run("vim --version", timeout=1)
    assert "vim: command not found" in output
    assert success is False
    success, output = terminal.run(
        "apt update && apt install -y sudo && sudo apt install -y vim"
    )
    assert success is True
    success, output = terminal.run("vim --version", timeout=1)
    assert success is True
    assert "VIM - Vi IMproved" in output


@pytest.if_docker_running
def test_terminal_cleanup(tmp_path):
    working_dir = str(tmp_path)
    terminal = DockerTerminal(working_dir=working_dir, base_image="ubuntu:latest")
    container_name = terminal.container.name
    terminal.clean_up()
    assert terminal._container is None
    time.sleep(10)  # give docker some time to remove the container
    client = docker.from_env()
    containers = client.containers.list(all=True, ignore_removed=True)
    assert container_name not in [c.name for c in containers]


@pytest.if_docker_running
def test_select_terminal_docker():
    config = {"type": "docker"}
    terminal = select_terminal(config)
    assert isinstance(terminal, DockerTerminal)
    assert config == {"type": "docker"}  # config should not be modified


@pytest.if_docker_running
def test_run_setup_commands_success(tmp_path):
    working_dir = str(tmp_path)
    setup_commands = ["touch test1.txt", "echo test > test2.txt"]
    terminal = DockerTerminal(
        working_dir, setup_commands=setup_commands, base_image="ubuntu:latest"
    )
    assert terminal.container is not None
    assert terminal.container.status == "running"
    _, output = terminal.run("ls", timeout=1)
    assert output == "test1.txt\ntest2.txt"


@pytest.if_docker_running
def test_run_setup_commands_failure(tmp_path):
    working_dir = str(tmp_path)
    setup_commands = ["echo install", "ls ./non_existent_dir"]
    with pytest.raises(UnrecoverableTerminalError, match="Failed to run setup command"):
        terminal = DockerTerminal(
            working_dir, setup_commands=setup_commands, base_image="ubuntu:latest"
        )
        terminal.container  # start the container


@pytest.if_docker_running
def test_copy_content(tmp_path):
    # Create a temporary source file
    source_dir = tmp_path / "source_dir"
    source_dir.mkdir()
    source_file = source_dir / "tmp.txt"
    with open(source_file, "w") as src_file:
        src_file.write("Hello World")

    terminal = DockerTerminal(base_image="ubuntu:latest")
    # Source must be a folder.
    with pytest.raises(ValueError, match="Source .* must be a directory."):
        terminal.copy_content(source_file)

    terminal.copy_content(source_dir)

    # Clean up the temporary source_dir
    source_file.unlink()
    source_dir.rmdir()

    # Verify the content was copied correctly
    _, output = terminal.run(f"cat {terminal.working_dir}/tmp.txt", timeout=1)
    assert output == "Hello World"


@pytest.if_docker_running
def test_unrecoverable_error_when_container_stops(tmp_path):
    working_dir = str(tmp_path)
    terminal = DockerTerminal(working_dir=working_dir, base_image="ubuntu:latest")
    try:
        container = terminal.container
        try:
            container.stop(timeout=1)
        except docker_errors.APIError:
            pass
        try:
            container.wait()
        except docker_errors.DockerException:
            pass

        with pytest.raises(UnrecoverableTerminalError):
            terminal.run("echo after stop", timeout=1)
    finally:
        terminal.clean_up()


@pytest.if_docker_running
def test_docker_terminal_run_timeout(tmp_path):
    """Test that commands that exceed the timeout are killed and return failure."""
    working_dir = str(tmp_path)
    terminal = DockerTerminal(working_dir=working_dir, base_image="ubuntu:latest")
    try:
        # Run a command that takes longer than the timeout
        entrypoint = "sleep 10 && echo done"
        success, output = terminal.run(entrypoint, timeout=2)
        assert success is False
        assert "timed out" in output.lower()
        assert "2 seconds" in output
    finally:
        terminal.clean_up()


@pytest.if_docker_running
def test_docker_terminal_run_default_timeout(tmp_path):
    """Test that the default timeout is applied when none is specified."""
    working_dir = str(tmp_path)
    terminal = DockerTerminal(working_dir=working_dir, base_image="ubuntu:latest")
    try:
        # Run a quick command without specifying timeout
        entrypoint = "echo 'Hello'"
        success, output = terminal.run(entrypoint)  # No timeout specified
        assert success is True
        assert output == "Hello"
        # Default command_timeout should be 300 seconds (5 minutes)
        assert terminal.command_timeout == 300
    finally:
        terminal.clean_up()


@pytest.if_docker_running
def test_docker_terminal_custom_command_timeout(tmp_path):
    """Test that custom command_timeout can be set via constructor."""
    working_dir = str(tmp_path)
    terminal = DockerTerminal(
        working_dir=working_dir, base_image="ubuntu:latest", command_timeout=60
    )
    try:
        assert terminal.command_timeout == 60
        # Quick command should still work
        success, output = terminal.run("echo 'test'")
        assert success is True
        assert output == "test"
    finally:
        terminal.clean_up()


@pytest.if_docker_running
def test_docker_terminal_nohup_with_subshell_returns_immediately(tmp_path):
    """Test that nohup commands with subshell return immediately in non-TTY mode.

    This test verifies the fix for issue #325 where nohup commands would cause
    the timeout wrapper to wait in non-TTY mode. Using (...) subshell creates
    a subprocess that exits immediately after backgrounding.
    """
    working_dir = str(tmp_path)
    terminal = DockerTerminal(
        working_dir=working_dir, base_image="ubuntu:latest", command_timeout=10
    )
    try:
        # Warm up the terminal with a dummy command to exclude container startup time
        terminal.run("echo 'warming up'")

        # Test that subshell with nohup returns immediately
        start_time = time.time()
        success, output = terminal.run("(nohup sleep 100 > /dev/null 2>&1 &)")
        elapsed = time.time() - start_time

        # Should return almost immediately (within 2 seconds, excluding container startup)
        assert success is True
        assert elapsed < 2, f"nohup command took {elapsed:.2f}s, expected < 2s"

        # Verify the background process is actually running
        success, output = terminal.run("pgrep -f 'sleep 100'")
        assert success is True
        # Should have at least one PID (may have multiple due to process hierarchy)
        pids = [line.strip() for line in output.strip().split("\n") if line.strip()]
        assert (
            len(pids) >= 1
        ), f"Expected to find at least one sleep process, got: {output}"
        assert all(
            pid.isdigit() for pid in pids
        ), f"Expected PIDs to be digits, got: {pids}"

        # Clean up the background process
        terminal.run("pkill -f 'sleep 100'")
    finally:
        terminal.clean_up()


@pytest.if_docker_running
def test_docker_terminal_nohup_without_redirection_may_timeout(tmp_path):
    """Test that nohup commands without redirection may not return immediately.

    This test demonstrates the problem that was fixed: without output redirection,
    the timeout command waits for file descriptors to close.
    """
    working_dir = str(tmp_path)
    terminal = DockerTerminal(
        working_dir=working_dir, base_image="ubuntu:latest", command_timeout=3
    )
    try:
        # Test that nohup WITHOUT redirection may hit the timeout
        start_time = time.time()
        success, output = terminal.run("nohup sleep 100 &")
        elapsed = time.time() - start_time

        # This will likely timeout after 3 seconds
        # The exact behavior depends on the shell, but it should take longer
        # than the properly redirected version
        assert elapsed >= 2, f"Expected command to take longer, took {elapsed:.2f}s"

        # Clean up any background processes
        terminal.run("pkill -f 'sleep 100'")
    finally:
        terminal.clean_up()


@pytest.if_docker_running
def test_docker_terminal_default_resource_limits():
    """Test that default resource limits are set correctly."""
    terminal = DockerTerminal(base_image="ubuntu:latest")
    try:
        assert terminal.mem_limit == "16G"
        assert terminal.pids_limit == 4096
        assert terminal.cpu_limit is None
        assert terminal.container.status == "running"
    finally:
        terminal.clean_up()


@pytest.if_docker_running
def test_docker_terminal_custom_mem_limit(tmp_path):
    """Test that custom mem_limit is applied to the container."""
    working_dir = str(tmp_path)
    terminal = DockerTerminal(
        working_dir=working_dir, base_image="ubuntu:latest", mem_limit="512M"
    )
    try:
        assert terminal.mem_limit == "512M"
        assert terminal.container.status == "running"
        # Verify the memory limit is applied inside the container via cgroup
        success, output = terminal.run(
            "cat /sys/fs/cgroup/memory.max 2>/dev/null || "
            "cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null",
            timeout=5,
        )
        assert success is True
        # 512M = 536870912 bytes
        assert "536870912" in output
    finally:
        terminal.clean_up()


@pytest.if_docker_running
def test_docker_terminal_custom_pids_limit(tmp_path):
    """Test that custom pids_limit is applied to the container."""
    working_dir = str(tmp_path)
    terminal = DockerTerminal(
        working_dir=working_dir, base_image="ubuntu:latest", pids_limit=100
    )
    try:
        assert terminal.pids_limit == 100
        assert terminal.container.status == "running"
        # Verify the PID limit via cgroup
        success, output = terminal.run(
            "cat /sys/fs/cgroup/pids.max 2>/dev/null || "
            "cat /sys/fs/cgroup/pids/pids.max 2>/dev/null",
            timeout=5,
        )
        assert success is True
        assert "100" in output
    finally:
        terminal.clean_up()


@pytest.if_docker_running
def test_docker_terminal_pids_limit_none(tmp_path):
    """Test that pids_limit=None allows unlimited PIDs."""
    working_dir = str(tmp_path)
    terminal = DockerTerminal(
        working_dir=working_dir, base_image="ubuntu:latest", pids_limit=None
    )
    try:
        assert terminal.pids_limit is None
        assert terminal.container.status == "running"
        # Container should run fine without PID limit
        success, output = terminal.run("echo 'no pids limit'", timeout=5)
        assert success is True
        assert "no pids limit" in output
    finally:
        terminal.clean_up()


@pytest.if_docker_running
def test_docker_terminal_custom_cpu_limit(tmp_path):
    """Test that custom cpu_limit is applied to the container."""
    working_dir = str(tmp_path)
    terminal = DockerTerminal(
        working_dir=working_dir, base_image="ubuntu:latest", cpu_limit=2.0
    )
    try:
        assert terminal.cpu_limit == 2.0
        assert terminal.container.status == "running"
        # Verify CPU quota via cgroup (2 cores = 200000 microseconds per 100000 period)
        success, output = terminal.run(
            "cat /sys/fs/cgroup/cpu.max 2>/dev/null || "
            "cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null",
            timeout=5,
        )
        assert success is True
        assert "200000" in output
    finally:
        terminal.clean_up()


@pytest.if_docker_running
def test_docker_terminal_resource_limits_via_select_terminal():
    """Test that resource limits can be configured via select_terminal config dict."""
    config = {
        "type": "docker",
        "mem_limit": "1G",
        "pids_limit": 2048,
        "cpu_limit": 1.5,
    }
    terminal = select_terminal(config)
    try:
        assert isinstance(terminal, DockerTerminal)
        assert terminal.mem_limit == "1G"
        assert terminal.pids_limit == 2048
        assert terminal.cpu_limit == 1.5
        # Verify config dict is not modified
        assert config == {
            "type": "docker",
            "mem_limit": "1G",
            "pids_limit": 2048,
            "cpu_limit": 1.5,
        }
    finally:
        terminal.clean_up()
