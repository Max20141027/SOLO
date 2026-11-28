from __future__ import annotations

import re
from pathlib import Path

NSI = Path(__file__).resolve().parents[2] / "install" / "windows" / "solo-setup.nsi"


def _defines() -> dict[str, str]:
    out: dict[str, str] = {}
    for line in NSI.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*!define\s+(\w+)\s+(['\"])(.*)\2\s*$", line)
        if m:
            out[m.group(1)] = m.group(3)
    return out


def test_the_last_page_of_setup_can_start_solo() -> None:
    # Setup's last page builds  Exec "$\"<program>$\" <parameters>"  from these two.
    # A plain quote inside the parameters ends that command early and makensis stops with
    # "Exec expects 1 parameters, got 2", which is how the 0.5.7 installer build failed.
    defines = _defines()
    assert defines["MUI_FINISHPAGE_RUN"] == "${SOLO_PY}"
    assert defines["MUI_FINISHPAGE_RUN_PARAMETERS"] == "${SOLO_LAUNCH}"
    launch = defines["SOLO_LAUNCH"]
    assert "launcher.py" in launch
    assert '"' not in launch.replace('$\\"', "")
    assert launch.count('$\\"') == 2
