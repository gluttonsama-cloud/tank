"""Launch one resumable experiment without tying its lifetime to the CLI."""

import os
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZipFile

from . import cycle_store as store
from .workspace import project_root, read_json, write_json

SDK_VERSION = "0.4.5"
RULES_VERSION = "2.7-prelim"
SDK_PROOF = "CYCLE-SHA256SUMS"
INVALID_EVIDENCE = 2
SUBMISSION_MANIFEST = "seedcup/server/evaluation_manifest.py"


def _interpreter(root):
    relative = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    python = store.folder(root) / f"sdk-{SDK_VERSION}" / relative
    if not python.is_file():
        raise ValueError(f"缺少训练 SDK {SDK_VERSION} 的 Python：{python}")
    return str(python)


def command(root, *args):
    return [_interpreter(root), "-B", "-m", "tank.cycle_fit", *args]


def environment(root):
    return os.environ | {"TANK_ROOT": str(root), "PYTHONPATH": str(root / "src"), "PYTHONUTF8": "1"}


def _install_manifest(root):
    from .eval_plan import _sdk_identity

    _sdk_identity(root)
    _, wheel = (root / "resource/SHA256SUMS").read_text(encoding="utf-8").split()
    with ZipFile(root / "resource" / wheel.lstrip("*")) as archive:
        content = archive.read(SUBMISSION_MANIFEST)
    site = subprocess.check_output(
        [_interpreter(root), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
        env=environment(root), text=True, encoding="utf-8",
    ).strip()
    path = Path(site) / SUBMISSION_MANIFEST
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def verify_report(root, line, number):
    completed = subprocess.run(
        command(root, "check", line, str(number)),
        cwd=root,
        env=environment(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if completed.returncode == INVALID_EVIDENCE:
        return False
    if completed.returncode:
        raise RuntimeError(f"训练运行环境校验失败：{completed.stderr.strip()}")
    return True


def _require_runtime():
    from seedcup import __version__
    from seedcup.game.rules import RULES_VERSION as installed_rules, VARIANT

    if (__version__, installed_rules, VARIANT) != (SDK_VERSION, RULES_VERSION, ""):
        raise ValueError(f"双线训练须使用官方 SDK {SDK_VERSION} / 规则 {RULES_VERSION}")


def work(root: Path, line: str, number: int, verify=False):
    from training.cycle_train import train

    from .eval_store import shard_lock

    out = store.round_dir(root, line, number)
    with shard_lock(out, "fit") as acquired:
        if not acquired or not store.enabled(root, line) or ((out / "result.json").exists() and not verify):
            return
        request = read_json(out / "request.json")
        try:
            write_json(out / "process.json", {
                "pid": os.getpid(), "at": time.time(), "python": sys.executable,
                "sdk": SDK_VERSION, "rules": RULES_VERSION,
            })
            if verify:
                from training.cycle_train import revalidate

                revalidate(root, out, workers=read_json(out / "workers.json")["workers"])
                return
            train(
                root,
                line,
                request["incumbent"],
                number,
                read_json(out / "workers.json")["workers"],
                out,
                recipient_incumbent=request["recipient"],
            )
        except Exception as error:
            write_json(out / "failure.json", {"error": str(error), "at": time.time()})
            raise


if __name__ == "__main__":
    root = project_root()
    mode = sys.argv[1]
    if mode == "install-manifest":
        _install_manifest(root)
        sys.exit()
    _require_runtime()
    if mode == "check":
        from training.cycle_protocol import game_protocol
        from training.cycle_train import verify_evidence

        out = store.round_dir(root, sys.argv[2], int(sys.argv[3]))
        protocol = game_protocol(root)
        try:
            verify_evidence(root, out, read_json(out / "result.json"), protocol=protocol)
        except ValueError as error:
            print(error, file=sys.stderr)
            sys.exit(INVALID_EVIDENCE)
    elif mode == "profile":
        from training.cycle_train import profile

        if not (store.folder(root) / "profile.json").is_file():
            profile(root)
    else:
        work(root, sys.argv[1], int(sys.argv[2]), sys.argv[3:] == ["verify"])
