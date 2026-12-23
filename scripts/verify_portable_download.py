"""Run both downloaded and bundled exports outside the source tree with sockets disabled."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import httpx

BASE_URL = os.environ.get("LAB_URL", "http://127.0.0.1:8741")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VENV_PYTEST = PROJECT_ROOT / ".venv" / "bin" / "pytest"


def _run_isolated_pytest(test_dir: Path, test_filename: str, work_dir: Path) -> None:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(work_dir),
        "AGNO_TELEMETRY": "false",
    }
    proc = subprocess.run(
        [str(VENV_PYTEST), "--disable-socket", "--allow-unix-socket", "-v", str(test_dir / test_filename)],
        cwd=str(work_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Portable pytest failed in {test_dir}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    print(f"PASS ({test_filename} from cwd={work_dir}):")
    for line in proc.stdout.splitlines():
        if "PASSED" in line or "passed" in line:
            print(" ", line)


def main() -> None:
    fixtures = PROJECT_ROOT / "data" / "fixtures"
    with httpx.Client(base_url=BASE_URL, timeout=15) as client:
        for workflow, stem, bundled_fixture, bundled_test in [
            ("webhook", "webhook_v3", "webhook_v3_live.replay.json", "test_webhook_v3_generated.py"),
            ("inventory", "inventory", "inventory.replay.json", "test_inventory.py"),
        ]:
            for source in ("download", "bundled"):
                with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as cwd:
                    directory = Path(tmp)
                    if source == "download":
                        test = f"test_{stem}_regression.py"
                        for kind, name in [("fixture", f"{stem}.replay.json"), ("pytest", test)]:
                            response = client.get(f"/api/flight-recorder/export/{kind}", params={"workflow": workflow})
                            response.raise_for_status()
                            assert name in response.headers["content-disposition"]
                            (directory / name).write_bytes(response.content)
                    else:
                        test = bundled_test
                        for name in (bundled_fixture, bundled_test):
                            shutil.copy2(fixtures / name, directory / name)
                    assert "/Users/" not in (directory / test).read_text()
                    _run_isolated_pytest(directory, test, Path(cwd))
    print("PORTABILITY_VERIFICATION_PASSED")


if __name__ == "__main__":
    main()
