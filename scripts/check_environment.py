"""Check the development environment; --app also checks bounded empty app startup."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys


def check_packages():
    import pose_while_inserting

    assert "omni.kit.app" not in sys.modules, "Package import started Kit"
    prefix = Path("/home/rlc123/anaconda3/envs/pose2insert")
    assert Path(sys.prefix) == prefix, sys.prefix
    assert sys.version_info[:2] == (3, 11)
    metadata = importlib.metadata.distribution("pose_while_inserting")
    direct = json.loads(metadata.read_text("direct_url.json"))
    assert direct["dir_info"]["editable"], direct
    import isaaclab
    import torch

    lab = Path(isaaclab.__file__).resolve().parents[3]
    commit = subprocess.check_output(["git", "-C", str(lab), "rev-parse", "HEAD"], text=True).strip()
    assert commit.startswith("37ddf62687"), commit
    assert Path(torch.__file__).is_relative_to(prefix), torch.__file__
    assert torch.cuda.is_available(), "CUDA unavailable"
    report = {
        "python": sys.version,
        "executable": sys.executable,
        "project_package": pose_while_inserting.__file__,
        "editable": direct,
        "isaaclab_package": isaaclab.__file__,
        "isaaclab_tag": subprocess.check_output(["git", "-C", str(lab), "describe", "--tags", "--exact-match"], text=True).strip(),
        "isaaclab_commit": commit,
        "isaacsim": (Path(os.environ["ISAAC_PATH"]) / "VERSION").read_text().strip(),
        "torch": torch.__version__,
        "torch_file": torch.__file__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0),
        "lightweight_import": True,
    }
    print(json.dumps(report, indent=2), flush=True)


def check_app():
    # Separate process: AppLauncher runs before any runtime/torch imports.
    code = '''
from isaaclab.app import AppLauncher
launcher = AppLauncher(headless=True, device="cuda:0", fast_shutdown=False)
app = launcher.app
try:
    for _ in range(10):
        app.update()
    print("EMPTY_APP_UPDATED_10", flush=True)
finally:
    app.close()
print("EMPTY_APP_CLOSED", flush=True)
'''
    log = Path.home() / ".cache/pose_while_inserting/empty-app.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as output:
        result = subprocess.run([sys.executable, "-u", "-c", code], stdout=output, stderr=subprocess.STDOUT, timeout=180)
    content = log.read_text(errors="replace")
    assert result.returncode == 0, f"App exit {result.returncode}; see {log}"
    assert "EMPTY_APP_UPDATED_10" in content and "EMPTY_APP_CLOSED" in content, f"App incomplete; see {log}"
    print(f"EMPTY_APP_OK: 10 updates, normal close, exit=0; log={log}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", action="store_true")
    args = parser.parse_args()
    check_packages()
    if args.app:
        check_app()
