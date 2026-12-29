#!/usr/bin/env python3
"""Builds the handheld's game from your own disc image, on a PC.

    python3 build_game.py [disc.iso] [--out DIR] [--jobs N]

This file is the front of a kit that make_kit.py assembles: a compiler, the
translator and the port's own code already compiled, and nothing of the game.
It reads the program out of your disc, translates it, compiles it, joins it to
the rest and leaves a `ports` folder to copy to the handheld. Stopped halfway,
it goes on from there the next time.

Only the Python standard library is used.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import hashlib
import json
import locale
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

KIT = Path(__file__).resolve().parent
EXE = ".exe" if os.name == "nt" else ""
SECTOR = 2048
# What one compiler may need at its worst, in MB.
JOB_MEMORY = 900

# The European disc's.
GAME_LANGUAGES = ("en", "fr", "de", "it", "es")

TEXTS = {
    "en": {
        "ask": "Drag your Dragon Quest VIII disc image (.iso) here and press Enter:\n> ",
        "read": "Reading the disc image",
        "bad_disc": "This is not the disc this kit is for ({version}).",
        "bad_file": "{name} in this image is not the original one. An altered image cannot be used.",
        "no_iso": "No such file: {path}",
        "translate": "Translating the game's code",
        "compile": "Compiling",
        "left": "about {minutes} min left",
        "link": "Putting it all together (some minutes)",
        "failed": "It failed while: {what}\nThe details are in {log}",
        "space": "Not enough room: {need} GB free are needed in {path}",
        "same": "Checked: the result is exactly the expected one.",
        "differs": "The game was built, but it is not byte for byte the one this kit was tested with.",
        "done": "Done in {minutes} min.\n\nCopy what is inside this folder to the `ports` folder of the handheld:\n  {out}\n"
                "and your disc image to ports/dq8/game/.\n\nKeep the result for yourself: it holds code of the game.",
        "again": "Close this window and open it again to go on from here.",
    },
    "es": {
        "ask": "Arrastra aquí tu imagen del disco de Dragon Quest VIII (.iso) y pulsa Intro:\n> ",
        "read": "Leyendo la imagen del disco",
        "bad_disc": "Este no es el disco para el que sirve esta herramienta ({version}).",
        "bad_file": "{name} no es el original en esta imagen. Una imagen modificada no sirve.",
        "no_iso": "No existe el archivo: {path}",
        "translate": "Traduciendo el código del juego",
        "compile": "Compilando",
        "left": "quedan unos {minutes} min",
        "link": "Uniendo todo (unos minutos)",
        "failed": "Ha fallado al: {what}\nLos detalles están en {log}",
        "space": "Falta sitio: hacen falta {need} GB libres en {path}",
        "same": "Comprobado: el resultado es exactamente el esperado.",
        "differs": "El juego se ha generado, pero no es idéntico byte a byte al que se probó con esta herramienta.",
        "done": "Terminado en {minutes} min.\n\nCopia lo que hay dentro de esta carpeta a la carpeta `ports` de la consola:\n  {out}\n"
                "y tu imagen del disco a ports/dq8/game/.\n\nGuarda el resultado para ti: contiene código del juego.",
        "again": "Cierra esta ventana y vuelve a abrirla para seguir desde aquí.",
    },
}


class Stop(Exception):
    """Something the player has to know; the message is already in their language."""


def system_language() -> str:
    """The two letters of the PC's language, or English's."""
    name = ""
    if os.name == "nt":
        try:
            name = locale.windows_locale.get(ctypes.windll.kernel32.GetUserDefaultUILanguage(), "")
        except (AttributeError, OSError):
            pass
    name = name or os.environ.get("LC_ALL") or os.environ.get("LANG") or ""
    return name[:2].lower() if name[:2].isalpha() else "en"


# ---------------------------------------------------------------------------
# The disc image (ISO 9660)
# ---------------------------------------------------------------------------

class Disc:
    def __init__(self, path: Path):
        self.file = path.open("rb")
        volume = self._sectors(16, SECTOR)
        if len(volume) < SECTOR or volume[1:6] != b"CD001":
            self.close()
            raise ValueError("not an ISO 9660 image")
        self.root = self._extent(volume[156:190])

    def close(self) -> None:
        self.file.close()

    def _sectors(self, sector: int, size: int) -> bytes:
        self.file.seek(sector * SECTOR)
        return self.file.read(size)

    @staticmethod
    def _extent(record: bytes) -> tuple[int, int]:
        return struct.unpack_from("<I", record, 2)[0], struct.unpack_from("<I", record, 10)[0]

    def _entries(self, extent: tuple[int, int]) -> dict[str, tuple[int, int]]:
        data = self._sectors(*extent)
        found, at = {}, 0
        while at < len(data):
            length = data[at]
            if length == 0:  # records do not cross sectors
                at = (at // SECTOR + 1) * SECTOR
                continue
            record = data[at:at + length]
            if length < 34:
                break
            name = record[33:33 + record[32]].decode("ascii", "replace")
            found[name.split(";")[0].upper()] = self._extent(record)
            at += length
        return found

    def read(self, name: str) -> bytes:
        extent = self.root
        for part in name.upper().split("/"):
            extent = self._entries(extent)[part]
        data = self._sectors(*extent)
        if len(data) != extent[1]:
            raise ValueError(f"{name} is cut short")
        return data


def read_disc(iso: Path, manifest: dict, out: Path, text: dict) -> None:
    try:
        disc = Disc(iso)
    except ValueError:
        raise Stop(text["bad_disc"].format(version=manifest["version"])) from None
    try:
        for name, digest in manifest["disc_files"].items():
            target = out / name
            if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == digest:
                continue
            try:
                data = disc.read(name)
            except (KeyError, ValueError):
                raise Stop(text["bad_disc"].format(version=manifest["version"])) from None
            if hashlib.sha256(data).hexdigest() != digest:
                raise Stop(text["bad_file"].format(name=name))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    finally:
        disc.close()


# ---------------------------------------------------------------------------
# Running the tools
# ---------------------------------------------------------------------------

class Tools:
    def __init__(self, manifest: dict, log: Path, text: dict):
        self.log = log
        self.text = text
        self.cwd = KIT / manifest["cwd"]
        self.names = {
            "{PYTHON}": sys.executable,
            "{CLANG}": str(KIT / "toolchain" / "bin" / f"clang++{EXE}"),
            "{CC}": str(KIT / "toolchain" / "bin" / f"clang{EXE}"),
            "{STRIP}": str(KIT / "toolchain" / "bin" / f"llvm-strip{EXE}"),
            "{RECOMPILER}": str(KIT / "toolchain" / "bin" / f"ps2_recomp{EXE}"),
        }
        self.environment = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
        self.lock = threading.Lock()
        self.running: set[subprocess.Popen] = set()
        self.stopped = False

    def run(self, command: list[str], what: str, cwd: Path | None = None) -> None:
        command = [self.names.get(word, word) for word in command]
        with self.lock:
            if self.stopped:
                raise KeyboardInterrupt
            process = subprocess.Popen(command, cwd=cwd or self.cwd, env=self.environment, stdin=subprocess.DEVNULL,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.running.add(process)
        output, _ = process.communicate()
        with self.lock:
            self.running.discard(process)
            stopped = self.stopped
            if process.returncode and not stopped:
                with self.log.open("ab") as log:
                    log.write((f"\n$ {' '.join(command)}\nexit code {process.returncode}\n").encode("utf-8", "replace"))
                    log.write(output)
        if stopped:
            raise KeyboardInterrupt
        if process.returncode:
            raise Stop(self.text["failed"].format(what=what, log=self.log))

    def stop(self) -> None:
        with self.lock:
            self.stopped = True
            for process in self.running:
                process.kill()


def compile_unit(tools: Tools, manifest: dict, unit: dict) -> None:
    target = tools.cwd / unit["out"]
    if target.is_file():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    source = tools.cwd / unit["src"]
    if "parts" in unit:
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("".join(f'#include "{part}"\n' for part in unit["parts"]), encoding="utf-8")
    # Under another name until it is whole, so that a stopped build never
    # leaves half a file that looks finished.
    partial = unit["out"] + ".tmp"
    words = {"{SRC}": unit["src"], "{OUT}": partial}
    tools.run([words.get(word, word) for word in manifest["commands"][unit["command"]]], unit["src"])
    os.replace(tools.cwd / partial, target)


def show(line: str, end: str = "\n") -> None:
    print(line, end=end, flush=True)


def compile_all(tools: Tools, manifest: dict, jobs: int, text: dict) -> None:
    for phase in ("headers", "units"):
        units = manifest[phase]
        total = sum(unit["cost"] for unit in units)
        done = sum(unit["cost"] for unit in units if (tools.cwd / unit["out"]).is_file())
        before, start = done, time.monotonic()
        # The long ones first: none is left alone at the end.
        waiting = sorted(units, key=lambda unit: -unit["cost"])
        pool = concurrent.futures.ThreadPoolExecutor(jobs)
        try:
            tasks = {pool.submit(compile_unit, tools, manifest, unit): unit for unit in waiting}
            for task in concurrent.futures.as_completed(tasks):
                task.result()
                if phase == "headers":
                    continue
                done = min(total, done + tasks[task]["cost"]) if time.monotonic() - start > 0.5 else done
                spent = time.monotonic() - start
                line = f"  {text['compile']}: {100 * done // total:3d} %"
                if spent > 20 and done > before:
                    minutes = max(1, round(spent * (total - done) / (done - before) / 60))
                    line += f", {text['left'].format(minutes=minutes)}"
                show(f"\r{line:<70}", end="")
        except BaseException:
            tools.stop()
            pool.shutdown(cancel_futures=True)
            show("")
            raise
        pool.shutdown()
        if phase == "units":
            show(f"\r  {text['compile']}: 100 %{'':<50}")


def link(tools: Tools, manifest: dict, target: dict, jobs: int, text: dict) -> Path:
    words = [word.replace("{JOBS}", str(jobs)) for word in target["link"]]
    # Through a file: the names are more than Windows takes in one command.
    listing = tools.cwd / "link.rsp"
    listing.write_text("\n".join(words) + "\n", encoding="utf-8")
    tools.run(["{CLANG}", "--rsp-quoting=posix", "@link.rsp"], text["link"])
    stripped = target["out"] + ".stripped"
    tools.run(["{STRIP}", "-o", stripped, target["out"]], text["link"])
    return tools.cwd / stripped


# ---------------------------------------------------------------------------
# The whole thing
# ---------------------------------------------------------------------------

def total_memory_mb() -> int:
    try:
        if os.name == "nt":
            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong) for name in
                    ("total", "free", "page_total", "page_free", "virtual_total", "virtual_free", "extended")]
            status = Status()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return status.total >> 20
            return 4096
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") >> 20
    except (AttributeError, OSError, ValueError):
        return 4096


def ask_iso(text: dict) -> Path:
    answer = input(text["ask"]).strip()
    # Windows quotes a dragged path with spaces; Linux terminals use '...'.
    return Path(answer.strip("\"'").strip())


def build(args: argparse.Namespace, manifest: dict, text: dict) -> None:
    start = time.monotonic()
    iso = args.iso or ask_iso(text)
    if not iso.is_file():
        raise Stop(text["no_iso"].format(path=iso))
    iso = iso.resolve()

    out = (args.out or KIT / "result").resolve()
    out.mkdir(parents=True, exist_ok=True)
    for path in (KIT, out):
        if shutil.disk_usage(path).free < manifest["need_gb"] << 30 and not (KIT / "work").exists():
            raise Stop(text["space"].format(need=manifest["need_gb"], path=path))

    work = KIT / "work"
    work.mkdir(exist_ok=True)
    tools = Tools(manifest, work / "log.txt", text)
    jobs = args.jobs or max(1, min(os.cpu_count() or 1, total_memory_mb() // JOB_MEMORY))

    show(f"1/4 {text['read']}")
    read_disc(iso, manifest, work / "disc", text)

    show(f"2/4 {text['translate']}")
    translated = work / "translated"
    if not translated.is_file():
        for command in manifest["translate"]:
            tools.run(command, text["translate"], KIT / "source")
        for command in manifest["generate"]:
            tools.run(command, text["translate"])
        translated.write_text("", encoding="utf-8")

    show(f"3/4 {text['compile']}")
    try:
        compile_all(tools, manifest, jobs, text)
    except KeyboardInterrupt:
        tools.stop()
        raise

    show(f"4/4 {text['link']}")
    ports = out / "ports"
    shutil.copytree(KIT / "port", ports, dirs_exist_ok=True, copy_function=shutil.copy)
    settings = ports / "dq8/dq8.conf"
    if args.language in GAME_LANGUAGES:
        settings.write_text(re.sub("(?m)^language=.*$", f"language={args.language}", settings.read_text()), newline="\n")
    same = True
    for target in manifest["targets"]:
        program = link(tools, manifest, target, jobs, text)
        same &= hashlib.sha256(program.read_bytes()).hexdigest() == target["sha256"]
        place = ports / "dq8" / target["name"]
        shutil.copyfile(program, place)
        place.chmod(0o755)

    show("\n" + text["same" if same else "differs"])
    show(text["done"].format(minutes=max(1, round((time.monotonic() - start) / 60)), out=ports))


def main() -> int:
    parser = argparse.ArgumentParser(description="Builds the handheld's game from your own disc image.")
    parser.add_argument("iso", nargs="?", type=Path, help="your disc image")
    parser.add_argument("--out", type=Path, help="where to leave the `ports` folder (default: result)")
    parser.add_argument("--jobs", type=int, help="how many files to compile at once")
    parser.add_argument("--language", choices=GAME_LANGUAGES, default=system_language(),
                        help="the game's language, and this tool's if it speaks it")
    args = parser.parse_args()
    text = TEXTS.get(args.language, TEXTS["en"])
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    manifest = json.loads((KIT / "kit.json").read_text(encoding="utf-8"))
    try:
        build(args, manifest, text)
    except Stop as error:
        show(f"\n{error}")
        return 1
    except (KeyboardInterrupt, EOFError):
        show(f"\n{text['again']}")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
