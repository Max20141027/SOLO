"""SOLO AI, part 2: "Ask SOLO", a small open model that runs on this computer.

The model (Microsoft Phi-3.5 mini, MIT licence, about 2.6 GB) is downloaded once, on
request, straight from its public page on Hugging Face into SOLO's own folder, and
checked against the checksums published there. Questions and answers never leave the
computer.
"""

from __future__ import annotations

import hashlib
import itertools
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

__all__ = ["MODEL", "SYSTEM_PROMPT", "AskManager"]

MODEL: dict[str, Any] = {
    "name": "Phi-3.5 mini (Microsoft, MIT licence)",
    "repo": "microsoft/Phi-3.5-mini-instruct-onnx",
    "revision": "7230dcd6c1dd28aab70f263ecc8734ec9d9bcb70",
    "folder": "cpu_and_mobile/cpu-int4-awq-block-128-acc-level-4",
    "approx_bytes": 2_782_186_064,
}
HF = "https://huggingface.co"
SPARE_BYTES = 1_000_000_000
MAX_NEW_TOKENS = 400
SYSTEM_PROMPT = (
    "You are the assistant inside SOLO, a free program that searches NASA TESS light curves for "
    "single dips that could be long-orbit planets crossing their stars. Answer in plain, short "
    "English for a student or amateur astronomer. Use only the facts you are given about the run "
    "or dip; if they don't answer the question, say you don't know and suggest where in SOLO to look. "
    "Never invent numbers. Call anything SOLO finds a 'candidate', never a discovery or a planet. "
    "SOLO's rating scale: 1 ruled out, 2 weak, 3 real dip but much unknown, 4 strong, 5 confirmed "
    "planet. A rating above 3 needs evidence such as more dips fitting one orbit or another "
    "telescope; the person's own rating always counts, yours is only a suggestion."
)


def supported() -> tuple[bool, str]:
    try:
        import onnxruntime_genai  # noqa: F401
    except Exception as exc:
        return False, f"the model runner isn't available on this computer ({type(exc).__name__})"
    return True, ""


class AskManager:
    def __init__(self, home: Path, *, http: Any = None) -> None:
        self.root = Path(home) / "ai" / "phi-3.5-mini"
        self.http = http
        self._lock = threading.Lock()
        self._gen_lock = threading.Lock()
        self.state: dict[str, Any] = {
            "downloading": False,
            "done_bytes": 0,
            "total_bytes": 0,
            "error": None,
        }
        self._model: Any = None
        self._tokenizer: Any = None
        self._answers: dict[int, dict[str, Any]] = {}
        self._ids = itertools.count(1)

    # ----- status and download ---------------------------------------------------------

    def installed(self) -> bool:
        return (self.root / ".complete").is_file()

    def status(self) -> dict[str, Any]:
        ok, why = supported()
        with self._lock:
            out = dict(self.state)
        out.update(
            installed=self.installed(),
            supported=ok,
            why_not=why,
            model=MODEL["name"],
            approx_bytes=MODEL["approx_bytes"],
            folder=str(self.root),
        )
        return out

    def _session(self) -> Any:
        if self.http is not None:
            return self.http
        import requests

        from solo import __version__

        s = requests.Session()
        s.headers["User-Agent"] = f"SOLO/{__version__}"
        return s

    def start_download(self) -> dict[str, Any]:
        with self._lock:
            if self.state["downloading"] or self.installed():
                return self.status()
            self.state.update(downloading=True, error=None, done_bytes=0)
        threading.Thread(target=self._download, name="solo-ai-download", daemon=True).start()
        return self.status()

    def _files(self) -> list[dict[str, Any]]:
        url = f"{HF}/api/models/{MODEL['repo']}/tree/{MODEL['revision']}/{MODEL['folder']}"
        r = self._session().get(url, timeout=60)
        r.raise_for_status()
        files = [f for f in r.json() if f.get("type") == "file"]
        if not files:
            raise RuntimeError("the model page lists no files")
        return files

    def _download(self) -> None:
        try:
            files = self._files()
            total = sum(int((f.get("lfs") or {}).get("size") or f.get("size") or 0) for f in files)
            self.root.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(self.root).free
            if free < total + SPARE_BYTES:
                raise RuntimeError(
                    f"not enough free space: needs {total / 1e9:.1f} GB plus 1 GB spare, has {free / 1e9:.1f} GB"
                )
            with self._lock:
                self.state["total_bytes"] = total
            done = 0
            for f in files:
                name = Path(f["path"]).name
                size = int((f.get("lfs") or {}).get("size") or f.get("size") or 0)
                want = (f.get("lfs") or {}).get("oid")
                target = self.root / name
                if target.is_file() and target.stat().st_size == size:
                    done += size
                    self._progress(done)
                    continue
                done = self._fetch(f["path"], target, size, want, done)
            (self.root / ".complete").write_text(str(MODEL["revision"]), encoding="utf-8")
        except Exception as exc:
            with self._lock:
                self.state["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            with self._lock:
                self.state["downloading"] = False

    def _progress(self, done: int) -> None:
        with self._lock:
            self.state["done_bytes"] = done

    def _fetch(self, path: str, target: Path, size: int, want: str | None, done: int) -> int:
        url = f"{HF}/{MODEL['repo']}/resolve/{MODEL['revision']}/{path}"
        part = target.with_name(target.name + ".part")
        digest = hashlib.sha256()
        got = 0
        with self._session().get(url, stream=True, timeout=(30, 120)) as r:
            r.raise_for_status()
            with part.open("wb") as out:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if not chunk:
                        continue
                    out.write(chunk)
                    digest.update(chunk)
                    got += len(chunk)
                    self._progress(done + got)
        if size and got != size:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"{target.name} came in at {got} bytes, expected {size}")
        if want and digest.hexdigest() != want:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"{target.name} did not match its published checksum")
        part.replace(target)
        return done + got

    def remove(self) -> None:
        with self._gen_lock:
            self._model = self._tokenizer = None
            shutil.rmtree(self.root, ignore_errors=True)

    # ----- asking ----------------------------------------------------------------------

    def ask(self, question: str, context: str) -> int:
        if not self.installed():
            raise RuntimeError("SOLO AI isn't downloaded yet")
        ok, why = supported()
        if not ok:
            raise RuntimeError(why)
        qid = next(self._ids)
        self._answers[qid] = {"text": "", "done": False, "error": None, "started": time.time()}
        threading.Thread(target=self._answer, args=(qid, question, context), daemon=True).start()
        return qid

    def answer(self, qid: int) -> dict[str, Any]:
        if qid not in self._answers:
            raise KeyError(qid)
        return dict(self._answers[qid])

    def _load(self) -> None:
        if self._model is None:
            import onnxruntime_genai as og

            self._model = og.Model(str(self.root))
            self._tokenizer = og.Tokenizer(self._model)

    def _answer(self, qid: int, question: str, context: str) -> None:
        slot = self._answers[qid]
        try:
            with self._gen_lock:
                self._load()
                prompt = build_prompt(question, context)
                self._generate(prompt, lambda piece: slot.__setitem__("text", slot["text"] + piece))
        except Exception as exc:
            slot["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            slot["done"] = True

    def _generate(self, prompt: str, emit: Callable[[str], None]) -> None:
        import onnxruntime_genai as og

        tokens = self._tokenizer.encode(prompt)
        params = og.GeneratorParams(self._model)
        params.set_search_options(max_length=len(tokens) + MAX_NEW_TOKENS, do_sample=False)
        gen = og.Generator(self._model, params)
        gen.append_tokens(tokens)
        stream = self._tokenizer.create_stream()
        while not gen.is_done():
            gen.generate_next_token()
            emit(stream.decode(gen.get_next_tokens()[0]))


def build_prompt(question: str, context: str) -> str:
    """Phi-3.5's chat format."""
    context = context.strip()[:6000]
    return (
        f"<|system|>\n{SYSTEM_PROMPT}<|end|>\n"
        f"<|user|>\nFacts from SOLO:\n{context or '(none: a general question)'}\n\n"
        f"Question: {question.strip()[:1000]}<|end|>\n<|assistant|>\n"
    )
