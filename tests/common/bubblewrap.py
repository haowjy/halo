"""Check whether this test host can start a Bubblewrap jail."""

import os
import shutil
import subprocess

from halo.env import env_flag


def has_bubblewrap_namespaces() -> bool:
    """Probe the host independently of the sandbox implementation."""
    if os.geteuid() != 0 or shutil.which("bwrap") is None:
        return False
    if env_flag("HALO_BWRAP_SYSBOX", default=False):
        if shutil.which("unshare") is None:
            return False
        probe = [
            "unshare",
            "--pid",
            "--fork",
            "--mount-proc",
            "--",
            "bwrap",
            "--ro-bind",
            "/",
            "/",
            "--ro-bind",
            "/proc",
            "/proc",
            "--dev",
            "/dev",
            "true",
        ]
    else:
        probe = ["bwrap", "--unshare-pid", "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev", "true"]
    return subprocess.run(probe, capture_output=True, check=False).returncode == 0
