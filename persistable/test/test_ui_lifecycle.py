import subprocess
import sys
import time

import pytest

pytest.importorskip("dash")


def _wait_for_marker(child, marker, timeout, phase):
    deadline = time.monotonic() + timeout
    while not marker.is_file():
        status = child.poll()
        if status is not None:
            if status:
                raise subprocess.CalledProcessError(status, child.args)
            if marker.is_file():
                return
            pytest.fail(f"The UI probe exited before {phase} completed")
        if time.monotonic() >= deadline:
            pytest.fail(f"The UI probe did not finish {phase} within {timeout} seconds")
        time.sleep(0.02)


def _run_ui_probe(tmp_path, setup, probe, timeout):
    ready = tmp_path / "ready"
    done = tmp_path / "done"
    source = (
        "from pathlib import Path\nimport sys\n" + setup
        + "\nPath(sys.argv[1]).touch()\n" + probe
        + "\nPath(sys.argv[2]).touch()\n"
    )
    command = [sys.executable, "-c", source, str(ready), str(done)]
    with subprocess.Popen(command) as child:
        try:
            _wait_for_marker(child, ready, 120, "setup")
            _wait_for_marker(child, done, timeout, "assertions")
        finally:
            if child.poll() is None:
                child.kill()


def test_save_before_ui_is_ready_does_not_block_cluster(tmp_path):
    _run_ui_probe(tmp_path, """
import numpy as np
from persistable import Persistable, PersistableInteractive

ui = PersistableInteractive(Persistable(np.array([[0.0], [1.0]]), n_jobs=1))
""", """
try:
    ui.save_ui_state()
except Exception as error:
    early_error = error
else:
    raise AssertionError("Saving must require a hydrated UI")
try:
    ui.cluster()
except ValueError as error:
    assert "No parameters were chosen" in str(error)
else:
    raise AssertionError("Clustering must require parameters")
assert isinstance(early_error, RuntimeError)
assert "not ready" in str(early_error)
""", timeout=8)


def test_quiet_startup_does_not_silence_another_click_command(tmp_path):
    _run_ui_probe(tmp_path, """
import socket
import time

import click
import numpy as np
from click.testing import CliRunner
from persistable import Persistable, PersistableInteractive

@click.command()
def separate_command():
    click.echo("normal output")
    click.secho("colored output", fg="green")

ui = PersistableInteractive(Persistable(np.array([[0.0], [1.0]]), n_jobs=1))
port = ui.start_ui(debug=False)
deadline = time.monotonic() + 30
while True:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.2):
            break
    except OSError as error:
        if time.monotonic() >= deadline:
            raise AssertionError("Dash did not start") from error
        time.sleep(0.02)
""", """
result = CliRunner().invoke(separate_command)
assert result.output == "normal output\\ncolored output\\n", repr(result.output)
""", timeout=15)
