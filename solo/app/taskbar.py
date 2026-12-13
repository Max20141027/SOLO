"""SOLO's own place on the Windows taskbar.

SOLO's window runs inside Python's program file, and SOLO is opened in two steps
(a shortcut starts the launcher, the launcher starts the window). Windows therefore
sees the window as some unnamed Python program: it shows it apart from a pinned
SOLO shortcut. Windows joins a window and a shortcut when both carry the same
"application id", so SOLO gives one id to its window and to its own shortcuts.

Standard library only. Everything here does nothing on macOS and Linux, and no
failure in here may stop SOLO from opening.
"""

from __future__ import annotations

import contextlib
import os
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

__all__ = ["APP_ID", "EXAMPLES_APP_ID", "app_id", "claim", "link_app_id", "stamp_shortcuts"]

APP_ID = "Max20141027.SOLO"
EXAMPLES_APP_ID = "Max20141027.SOLO.Examples"
LINK_NAMES = ("SOLO.lnk", "SOLO (example stars).lnk")

_SHELL_LINK = "{00021401-0000-0000-C000-000000000046}"
_ISHELLLINKW = "{000214F9-0000-0000-C000-000000000046}"
_IPERSISTFILE = "{0000010B-0000-0000-C000-000000000046}"
_IPROPERTYSTORE = "{886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99}"
_APP_ID_KEY = ("{9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3}", 5)  # System.AppUserModel.ID
_VT_LPWSTR = 31
_READ_WRITE = 2
_CSIDL_PROGRAMS, _CSIDL_DESKTOP = 0x0002, 0x0010


def app_id(demo: bool = False) -> str:
    """The example stars are their own program on the taskbar, like their own shortcut."""
    return EXAMPLES_APP_ID if demo else APP_ID


def set_process_app_id(value: str) -> bool:
    """Tell Windows which program this process is. Must happen before a window opens."""
    if os.name != "nt":
        return False
    try:
        import ctypes

        api: Any = ctypes
        return bool(
            api.windll.shell32.SetCurrentProcessExplicitAppUserModelID(ctypes.c_wchar_p(value)) == 0
        )
    except Exception:
        return False


def _types() -> Any:
    import ctypes
    from ctypes import wintypes

    class Guid(ctypes.Structure):
        _fields_ = [
            ("a", wintypes.DWORD),
            ("b", wintypes.WORD),
            ("c", wintypes.WORD),
            ("d", ctypes.c_ubyte * 8),
        ]

    class Key(ctypes.Structure):
        _fields_ = [("fmtid", Guid), ("pid", wintypes.DWORD)]

    class Variant(ctypes.Structure):
        _fields_ = [
            ("vt", ctypes.c_ushort),
            ("r1", ctypes.c_ushort),
            ("r2", ctypes.c_ushort),
            ("r3", ctypes.c_ushort),
            ("text", ctypes.c_void_p),
            ("more", ctypes.c_void_p),
        ]

    return ctypes, Guid, Key, Variant


def _guid(ctypes: Any, kind: Any, text: str) -> Any:
    out = kind()
    ctypes.oledll.ole32.CLSIDFromString(ctypes.c_wchar_p(text), ctypes.byref(out))
    return out


def _method(ctypes: Any, obj: Any, index: int, *argtypes: Any, result: Any = None) -> Any:
    """Method number ``index`` of a COM object, ready to call with the object first."""
    table = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
    kind = ctypes.WINFUNCTYPE(result or ctypes.HRESULT, ctypes.c_void_p, *argtypes)
    return kind(table[index])


class _Link:
    """One shortcut file, open for reading and changing."""

    def __init__(self, ctypes: Any, kinds: tuple[Any, Any, Any], path: Path) -> None:
        self.c = ctypes
        self.guid, self.key_kind, self.variant = kinds
        self.path = path
        self.held: list[Any] = []
        self.link = ctypes.c_void_p()
        ctypes.oledll.ole32.CoCreateInstance(
            ctypes.byref(_guid(ctypes, self.guid, _SHELL_LINK)),
            None,
            1,
            ctypes.byref(_guid(ctypes, self.guid, _ISHELLLINKW)),
            ctypes.byref(self.link),
        )
        self.held.append(self.link)
        self.file = self._ask(_IPERSISTFILE)
        _method(ctypes, self.file, 5, ctypes.c_wchar_p, ctypes.c_ulong)(
            self.file, str(path), _READ_WRITE
        )
        self.store = self._ask(_IPROPERTYSTORE)
        self.key = self.key_kind(_guid(ctypes, self.guid, _APP_ID_KEY[0]), _APP_ID_KEY[1])

    def _ask(self, iid: str) -> Any:
        c = self.c
        out = c.c_void_p()
        _method(c, self.link, 0, c.POINTER(self.guid), c.POINTER(c.c_void_p))(
            self.link, c.byref(_guid(c, self.guid, iid)), c.byref(out)
        )
        self.held.append(out)
        return out

    def _text(self, index: int, *extra: Any, argtypes: tuple[Any, ...] = ()) -> str:
        c = self.c
        buf = c.create_unicode_buffer(2048)
        _method(c, self.link, index, c.c_wchar_p, c.c_int, *argtypes)(
            self.link, buf, len(buf), *extra
        )
        return str(buf.value)

    def target(self) -> str:
        return self._text(3, None, 0, argtypes=(self.c.c_void_p, self.c.c_ulong))

    def arguments(self) -> str:
        return self._text(10)

    def app_id(self) -> str | None:
        c = self.c
        value = self.variant()
        _method(c, self.store, 5, c.POINTER(self.key_kind), c.POINTER(self.variant))(
            self.store, c.byref(self.key), c.byref(value)
        )
        try:
            if value.vt == _VT_LPWSTR and value.text:
                return str(c.wstring_at(value.text))
            return None
        finally:
            c.windll.ole32.PropVariantClear(c.byref(value))

    def set_app_id(self, text: str) -> None:
        c = self.c
        buf = c.create_unicode_buffer(text)
        value = self.variant(vt=_VT_LPWSTR, text=c.cast(buf, c.c_void_p).value)
        _method(c, self.store, 6, c.POINTER(self.key_kind), c.POINTER(self.variant))(
            self.store, c.byref(self.key), c.byref(value)
        )
        _method(c, self.store, 7)(self.store)
        _method(c, self.file, 6, c.c_wchar_p, c.c_int)(self.file, str(self.path), 1)

    def close(self) -> None:
        for obj in reversed(self.held):
            with contextlib.suppress(Exception):
                _method(self.c, obj, 2, result=self.c.c_ulong)(obj)
        self.held = []


@contextlib.contextmanager
def _open(path: Path) -> Iterator[_Link]:
    ctypes, guid, key, variant = _types()
    started = ctypes.windll.ole32.CoInitializeEx(None, 2)
    link = None
    try:
        link = _Link(ctypes, (guid, key, variant), path)
        yield link
    finally:
        if link is not None:
            link.close()
        if started in (0, 1):
            ctypes.windll.ole32.CoUninitialize()


def link_app_id(path: Path) -> str | None:
    """The application id written in a shortcut file, or None."""
    if os.name != "nt":
        return None
    try:
        with _open(Path(path)) as link:
            return link.app_id()
    except Exception:
        return None


def link_folders() -> list[Path]:
    """Where SOLO's shortcuts can be: Start menu, desktop, and what the user pinned."""
    if os.name != "nt":
        return []
    import ctypes

    api: Any = ctypes
    out: list[Path] = []
    for csidl in (_CSIDL_PROGRAMS, _CSIDL_DESKTOP):
        buf = ctypes.create_unicode_buffer(260)
        with contextlib.suppress(Exception):
            if api.windll.shell32.SHGetFolderPathW(None, csidl, None, 0, buf) == 0 and buf.value:
                out.append(Path(buf.value))
    appdata = os.environ.get("APPDATA")
    if appdata:
        pinned = Path(appdata) / "Microsoft" / "Internet Explorer" / "Quick Launch" / "User Pinned"
        out += [pinned / "TaskBar", pinned / "StartMenu"]
    return out


def stamp_shortcuts(root: Path, folders: list[Path] | None = None) -> list[Path]:
    """Write SOLO's id into the shortcuts that open the copy installed in ``root``.

    Returns the shortcuts that were changed. A shortcut that already has the id, or
    that opens some other program or another copy of SOLO, is left alone.
    """
    if os.name != "nt":
        return []
    base = str(root).rstrip("\\/").lower() + "\\"
    changed: list[Path] = []
    for folder in link_folders() if folders is None else folders:
        for name in LINK_NAMES:
            path = folder / name
            try:
                if not path.is_file():
                    continue
                with _open(path) as link:
                    if not link.target().lower().startswith(base):
                        continue
                    want = app_id("--demo" in link.arguments())
                    if link.app_id() != want:
                        link.set_app_id(want)
                        changed.append(path)
            except Exception:
                continue
    return changed


def claim(demo: bool, root: Path | None) -> None:
    """Call once, before SOLO's window opens. ``root`` is the installed copy, if any."""
    if os.name != "nt":
        return
    set_process_app_id(app_id(demo))
    if root is not None:
        threading.Thread(
            target=stamp_shortcuts, args=(root,), name="solo-shortcuts", daemon=True
        ).start()
