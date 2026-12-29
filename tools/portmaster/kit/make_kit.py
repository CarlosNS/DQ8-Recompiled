#!/usr/bin/env python3
"""Turns a finished handheld build into a kit that anyone can finish with their
own disc: the port's code goes in compiled, the game's stays out, and what is
left to do on the player's PC goes into kit.json for build_game.py.

    python3 tools/portmaster/kit/make_kit.py --build build/arm64 --name dq8-gpu \\
        [--build build/arm64-cpu --name dq8] --sysroot DIR --toolchain DIR \\
        --recompiler FILE --recompiler-deps DIR [--python DIR] --port DIR \\
        --license FFmpeg-LGPL-2.1.txt=FILE --disc DIR --out DIR

--build       a build of the linux-arm64-portmaster preset with the game linked,
              made with this same toolchain. Several share their game objects
--toolchain   llvm-mingw, for the system the kit is for (its clang and lld also
              write aarch64 Linux programs)
--recompiler  ps2_recomp for that system
--python      a Python for that system to carry along (Windows); without it, the
              kit uses the system's
--recompiler-deps  the _deps folder of the build that made it, for the licenses
--license     a license from outside this tree and the sysroot, as NAME=FILE
--port        the PortMaster folder without the game (package.sh --empty)
--disc        the extracted disc files the build came from, only to check that
              nothing of them is in the kit

A file belongs to the game when anything it was compiled from was translated
from the disc. Everything else is the port's.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
VERSION = "SLES_539.74"
SOURCE = "source"
# What setup.py recompile and the VU1 generators run on.
SCRIPTS = ("setup.py", f"config/{VERSION}", "config/common", "tools/mwo3",
           "thirdparty/PS2Recomp/tools")
# Names and declarations of the game's functions, which config/ lists anyway.
DECLARATIONS = {"ps2_recompiled_functions.h", "ps2_recompiled_stubs.h"}
PROFILE = "-fprofile-instr-use="
# llvm-mingw's clang for Windows was built to prefer LLVM's own libraries. The
# choice reaches the code too: with libgcc, clang turns function multiversioning off.
LIBRARIES = ["-stdlib=libstdc++", "--rtlib=libgcc", "--unwindlib=libgcc"]
# Of the toolchain, only what compiles C++ for the handheld.
TOOLS = {"clang": "clang-18", "clang++": "clang-18", "ld.lld": "ld.lld", "llvm-strip": "llvm-strip"}


def output_of(*command: str, cwd: Path | None = None) -> str:
    return subprocess.run(command, cwd=cwd, check=True, stdout=subprocess.PIPE, text=True).stdout


class Build:
    """One ninja build tree, as commands and dependencies."""

    def __init__(self, path: Path, name: str, sysroot: Path):
        self.path, self.name, self.sysroot = path.resolve(), name, sysroot
        self.compiles: dict[str, list[str]] = {}
        self.archives: dict[str, list[str]] = {}
        self.generators: list[list[str]] = []
        self.link: list[str] = []
        for line in output_of("ninja", "-t", "commands", "src/runtime/dq8", cwd=self.path).splitlines():
            for part in line.split(" && "):
                words = shlex.split(part)
                if not words:
                    continue
                if "-c" in words and "-o" in words:
                    self.compiles[words[words.index("-o") + 1]] = words
                elif Path(words[0]).name.startswith("llvm-ar"):
                    self.archives[words[2]] = words[3:]
                elif "-o" in words and words[words.index("-o") + 1] == "src/runtime/dq8":
                    self.link = words
                elif len(words) > 1 and "/compile_vu_" in words[1]:
                    self.generators.append(words)
        if not self.link:
            sys.exit(f"{path}: found no link of src/runtime/dq8")
        self.deps: dict[str, list[str]] = {}
        current = ""
        for line in output_of("ninja", "-t", "deps", cwd=self.path).splitlines():
            if line.startswith("    "):
                self.deps[current].append(os.path.normpath(self.path / line.strip()))
            elif ": #deps" in line:
                if "(VALID)" not in line:
                    sys.exit(f"{path}: the build is not finished ({line})")
                current = line.split(": #deps")[0]
                self.deps[current] = []

    def of_the_game(self, target: str) -> bool:
        """Whether anything the object was compiled from came off the disc."""
        command = self.compiles[target]
        sources = self.deps.get(target, []) + [os.path.normpath(self.path / command[command.index("-c") + 1])]
        if target not in self.deps:
            sys.exit(f"{target}: ninja knows no dependencies of it; build it first")
        for source in map(Path, sources):
            if source.name in DECLARATIONS:
                continue
            if source.is_relative_to(REPO / "build" / "generated"):
                return True
            if source.is_relative_to(self.path) and source.parent.name == "generated" and source.name.startswith("vu_"):
                return True
            # CMake's batches of the game's files; the batch itself is no secret,
            # but it only exists for them.
            if "dq8_generated.dir" in source.parts or any(part.startswith("dq8_ovl_") for part in source.parts):
                return True
        return False


class Kit:
    def __init__(self, out: Path, sysroot: Path):
        self.out, self.sysroot = out, sysroot
        self.carried: set[Path] = set()
        self.profile: Path | None = None

    def place(self, path: str | Path) -> Path | None:
        """Where a file of this machine goes in the kit, from the kit's root."""
        path = Path(os.path.normpath(path))
        if path.is_relative_to(self.sysroot):
            return Path("sysroot") / path.relative_to(self.sysroot)
        if path.is_relative_to(REPO):
            return Path(SOURCE) / path.relative_to(REPO)
        return None

    def carry(self, path: str | Path) -> None:
        path = Path(os.path.normpath(path))
        place = self.place(path)
        if place is None or place in self.carried or not path.is_file():
            return
        self.carried.add(place)
        target = self.out / place
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)

    def words(self, words: list[str], build: Build) -> list[str]:
        """A command with every path from the directory it runs in."""
        depth = len(build.path.relative_to(REPO).parts)
        up = "/".join([".."] * depth)
        swaps = ((str(build.path) + "/", ""), (str(build.path), "."), (str(REPO), up),
                 (str(self.sysroot), f"{up}/../sysroot"))
        done = []
        for word in words:
            if word.startswith(PROFILE):
                self.profile = Path(word[len(PROFILE):])
                word = f"{PROFILE}{up}/profile.profdata"
            for old, new in swaps:
                word = word.replace(old, new)
            if re.search(r"(^|=|-I|-L)/", word) and not word.startswith("-Wl"):
                sys.exit(f"a path of this machine is left in a command: {word}")
            done.append(word)
        return done


def compile_command(words: list[str]) -> tuple[list[str], str]:
    """The command with places for its files, and its source."""
    source, words, kept, skip = words[words.index("-c") + 1], list(words), [], False
    compiler = "{CLANG}" if Path(words[0]).name.endswith("++") else "{CC}"
    at = 1
    while at < len(words):
        word = words[at]
        if word in ("-MT", "-MF"):
            at += 2
        elif word == "-MD":
            at += 1
        elif word == "-o":
            kept += ["-o", "{OUT}"]
            at += 2
        elif word == "-c":
            kept += ["-c", "{SRC}"]
            at += 2
        else:
            kept.append(word)
            at += 1
    return [compiler, *(LIBRARIES[:2] if compiler == "{CLANG}" else []), *kept, "-w"], source


def add_game_objects(kit: Kit, build: Build, manifest: dict, game: set[str]) -> None:
    commands = {json.dumps(command): index for index, command in enumerate(manifest["commands"])}
    known = {unit["out"] for unit in manifest["headers"] + manifest["units"]}
    for target in sorted(game):
        if target in known:
            continue
        command, source = compile_command(build.compiles[target])
        command = kit.words(command, build)
        if any(word.startswith("-D") and '.inc"' in word for word in command):
            # Those names were whole paths, and are now from the folder it runs in.
            command.insert(1, "-I.")
        key = json.dumps(command)
        if key not in commands:
            commands[key] = len(manifest["commands"])
            manifest["commands"].append(command)
        path = Path(source)
        unit = {"command": commands[key], "src": kit.words([source], build)[0], "out": target}
        if "/Unity/unity_" in source and "dq8_generated.dir" in source:
            # The names of the functions' files, all in the include path.
            parts = re.findall(r'#include "([^"]+)"', path.read_text())
            unit["parts"] = [Path(part).name for part in parts]
            cost = sum(Path(part).stat().st_size for part in parts)
        else:
            cost = (build.path / path).stat().st_size
            if "/generated/" not in source and not path.is_relative_to(REPO / "build" / "generated"):
                kit.carry(build.path / path)
        # A program's worth of set-up each, in bytes of source.
        unit["cost"] = cost + 60000
        manifest["headers" if target.endswith(".pch") else "units"].append(unit)
        for dependency in build.deps[target]:
            path = Path(dependency)
            generated = (path.is_relative_to(REPO / "build" / "generated")
                         or (path.is_relative_to(build.path) and path.parent.name == "generated"
                             and path.name.startswith("vu_")))
            if not generated and path.suffix != ".pch" and "/Unity/" not in dependency:
                kit.carry(path)


def add_target(kit: Kit, build: Build, first: Build, manifest: dict, game: set[str]) -> None:
    """Our objects into the kit, and the link with the game's in their place."""
    link: list[str] = []
    ours = 0

    def objects(names: list[str]) -> list[str]:
        nonlocal ours
        placed = []
        for name in names:
            if name in game:
                placed.append(name)  # compiled once for every program
            else:
                kit.carry(build.path / name)
                placed.append(from_first(name))
                ours += 1
        return placed

    def from_first(name: str) -> str:
        """An object of this build, from the folder where the kit links."""
        return os.path.relpath(build.path / name, first.path).replace(os.sep, "/")

    words = build.link[1:]
    for word in words:
        if word in build.archives:
            members = build.archives[word]
            if any(member in game for member in members):
                # The same as an archive of them, without making it.
                link += ["-Wl,--start-lib", *objects(members), "-Wl,--end-lib"]
            else:
                kit.carry(build.path / word)
                link.append(from_first(word))
        elif word.endswith(".o"):
            link += objects([word])
        else:
            link.append(word)
    # lld goes back to earlier archives by itself, and takes no libs in a group.
    for word in ("--start-group", "--end-group"):
        while word in link:
            at = link.index(word)
            del link[at - 1:at + 1]  # with its -Xlinker
    link[link.index("-o") + 1] = f"src/runtime/{build.name}"
    link = LIBRARIES + kit.words(link, build) + ["-Wl,--thinlto-jobs={JOBS}"]

    # What the linker reads of the system, startup files included.
    traced = output_of(*build.link, "-Wl,--trace", "-Wl,--lto-O0", "-Wl,--lto-CGO0", "-o", "/dev/null", cwd=build.path)
    for line in traced.splitlines():
        path = re.sub(r"\(.*\)$", "", line.strip())
        path = os.path.normpath(build.path / path)
        if Path(path).is_relative_to(kit.sysroot):
            kit.carry(path)
    for word in build.link:  # libraries named, whether anything of them was used or not
        kit.carry(word)
    # Linker scripts name others, and clang looks for its GCC by these.
    libraries = kit.sysroot / "usr/lib/aarch64-linux-gnu"
    for name in ("libc.so", "libm.so", "libc_nonshared.a", "libpthread.a", "libpthread.so"):
        kit.carry(libraries / name)
    for name in ("libc.so.6", "libm.so.6", "libmvec.so.1", "ld-linux-aarch64.so.1"):
        for folder in ("lib/aarch64-linux-gnu", "lib"):
            kit.carry(kit.sysroot / folder / name)
    for path in (kit.sysroot / "usr/lib/gcc/aarch64-linux-gnu").glob("*/*"):
        if path.name in ("crtbegin.o", "crtbeginS.o", "crtend.o", "crtendS.o", "libgcc.a", "libgcc_eh.a",
                         "libstdc++.a", "libatomic.a", "libatomic.so", "libgcc_s.so"):
            kit.carry(path)

    program = build.path / "src/runtime/dq8"
    # An id made by the linker also covers symbol names that depend on the folder,
    # which the stripped program does not have. Give the player's the same id.
    notes = output_of(str(Path(build.link[0]).with_name("llvm-readelf")), "-n", str(program), cwd=build.path)
    build_id = re.search(r"Build ID: ([0-9a-f]+)", notes)
    if not build_id or "-Wl,--build-id" not in link:
        raise SystemExit(f"{program} has no build id: link it with the linux-arm64-portmaster preset")
    link[link.index("-Wl,--build-id")] = f"-Wl,--build-id=0x{build_id[1]}"
    stripped = kit.out / f"{build.name}.stripped"
    subprocess.run([str(Path(build.link[0]).with_name("llvm-strip")), "-o", str(stripped), str(program)], check=True)
    manifest["targets"].append({"name": build.name, "out": f"src/runtime/{build.name}", "link": link,
                                "sha256": hashlib.sha256(stripped.read_bytes()).hexdigest()})
    stripped.unlink()
    print(f"{build.name}: {ours} objects of ours carried compiled")


def add_toolchain(out: Path, toolchain: Path, recompiler: Path, python: Path | None) -> None:
    windows = recompiler.suffix == ".exe"
    exe = ".exe" if windows else ""
    bin_dir = out / "toolchain/bin"
    bin_dir.mkdir(parents=True)
    for name, source in TOOLS.items():
        shutil.copy(toolchain / "bin" / (source + exe), bin_dir / (name + exe))
    shutil.copy(recompiler, bin_dir / ("ps2_recomp" + exe))
    if windows:
        needed = ("libLLVM-18.dll", "libclang-cpp.dll", "libc++.dll", "libunwind.dll", "libwinpthread-1.dll")
        for name in needed:
            shutil.copy(toolchain / "bin" / name, bin_dir / name)
    else:
        (out / "toolchain/lib").mkdir()
        for name in ("libLLVM.so.18.1", "libclang-cpp.so.18.1"):
            shutil.copy(toolchain / "lib" / name, out / "toolchain/lib" / name)
    # The compiler's own headers, without those of other processors.
    resources = next((toolchain / "lib/clang").iterdir())
    headers = out / "toolchain/lib/clang" / resources.name / "include"
    headers.mkdir(parents=True)
    for path in (resources / "include").iterdir():
        if path.is_file() and (path.name.startswith(("std", "__std", "arm_", "arm64", "limits", "float", "inttypes",
                                                     "iso646", "unwind", "tgmath", "__stdarg", "__stddef"))):
            shutil.copy(path, headers / path.name)
    license_file = toolchain / "LICENSE.TXT"
    (out / "licenses").mkdir(exist_ok=True)
    if license_file.is_file():
        shutil.copy(license_file, out / "licenses/LLVM-and-mingw-w64.txt")
    if python:
        shutil.copytree(python, out / "python", ignore=shutil.ignore_patterns(
            "test", "tests", "__pycache__", "*.pyc", "idlelib", "ensurepip", "Scripts", "include", "libs",
            "site-packages", "turtledemo", "*.pdb", "venv", "lib2to3"))


def add_licenses(kit: Kit, first: Build, recompiler_deps: Path, more: list[str]) -> None:
    """The licenses of all that is in the kit, ours included."""
    documents = kit.sysroot / "usr/share/doc"
    fetched = first.path / "_deps"
    sources = {
        "DQ8-Recompiled-GPL-3.txt": REPO / "LICENSE",
        "NOTICE.txt": REPO / "NOTICE",
        "PS2Recomp-GPL-3.txt": REPO / "thirdparty/PS2Recomp/LICENSE",
        "Dear-ImGui.txt": REPO / "thirdparty/imgui/LICENSE.txt",
        "Vollkorn-OFL.txt": REPO / "res/menu/menu-font-OFL.txt",
        "raylib.txt": fetched / "raylib-src/LICENSE",
        "sse2neon.txt": fetched / "sse2neon-src/LICENSE",
        "SDL3.txt": kit.sysroot / "usr/local/share/licenses/SDL3/LICENSE.txt",
        "glibc.txt": documents / "libc6-dev/copyright",
        "GCC-runtime.txt": documents / "gcc-12-base/copyright",
        "ELFIO.txt": recompiler_deps / "elfio-src/LICENSE.txt",
        "fmt.txt": recompiler_deps / "fmt-src/LICENSE",
        "libdwarf.txt": recompiler_deps / "libdwarf-src/COPYING",
        "rabbitizer.txt": recompiler_deps / "rabbitizer-src/LICENSE",
        "toml11.txt": recompiler_deps / "toml11-src/LICENSE",
    }
    for entry in more:
        name, _, path = entry.partition("=")
        sources[name] = Path(path)
    folder = kit.out / "licenses"
    folder.mkdir(exist_ok=True)
    for name, path in sources.items():
        if not path.is_file():
            sys.exit(f"no license for {name}: {path} is missing")
        shutil.copyfile(path, folder / name)
    # And with what the player copies to the handheld.
    shutil.copytree(folder, kit.out / "port/dq8/licenses", dirs_exist_ok=True)


def public_tables(sysroot: Path) -> bytes:
    """What the game's C and C++ libraries share with everybody's: digits of pi,
    powers of ten, names of standard types."""
    libraries = [sysroot / "usr/lib/aarch64-linux-gnu/libm.so.6", sysroot / "lib/aarch64-linux-gnu/libm.so.6",
                 *sorted((sysroot / "usr/lib/gcc/aarch64-linux-gnu").glob("*/libstdc++.a"))]
    data = [path.read_bytes() for path in libraries if path.is_file()]
    # fdlibm's npio2_hw: the high words of the first multiples of pi/2.
    data.append(b"".join(struct.pack("<d", n * math.pi / 2)[4:] for n in range(1, 33)))
    data.append(b"".join(struct.pack("<H", n) for n in range(1024)))
    return b"\0".join(data)


def check_nothing_of_the_game(out: Path, disc: Path, builds: list[Build], games: dict[str, set[str]],
                              public: bytes = b"") -> None:
    """The last gate: no piece of the disc's files, no object of the game."""
    piece = 32
    pieces: set[bytes] = set()
    for path in [disc / VERSION, *sorted((disc / "BIN").glob("*.BIN"))]:
        data = path.read_bytes()
        for at in range(len(data) - piece):
            chunk = data[at:at + piece]
            if len(set(chunk)) > 12:  # neither padding nor a plain table
                pieces.add(chunk)
    game_objects = {(build.path / name).name for build in builds for name in games[build.name]}
    found = []
    for path in sorted(p for p in out.rglob("*") if p.is_file()):
        relative = path.relative_to(out)
        if relative.parts[0] in ("toolchain", "python"):
            continue
        if (path.name in game_objects or "build/generated" in relative.as_posix()
                or path.name.startswith(("vu_static", "vu_programs"))):
            found.append(f"{relative}: made from the disc")
            continue
        data = path.read_bytes()
        # All positions of the disc against every 32nd of the kit's: any copy of
        # 64 bytes or more is seen, however it is aligned.
        for at in range(0, len(data) - piece + 1, piece):
            if data[at:at + piece] in pieces and data[at:at + piece] not in public:
                found.append(f"{relative}: bytes of the disc at {at}")
                break
    if found:
        sys.exit("the kit holds something of the game:\n  " + "\n  ".join(found[:20]))
    print(f"checked: none of {len(pieces)} pieces of the disc's programs is in the kit")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", action="append", type=Path, required=True)
    parser.add_argument("--name", action="append", required=True)
    for name in ("sysroot", "toolchain", "recompiler", "port", "disc", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--python", type=Path)
    parser.add_argument("--recompiler-deps", type=Path, required=True)
    parser.add_argument("--license", action="append", default=[], metavar="NAME=FILE")
    args = parser.parse_args()
    if len(args.build) != len(args.name):
        sys.exit("one --name for each --build")
    if args.out.exists():
        sys.exit(f"{args.out} is already there")

    kit = Kit(args.out.resolve(), args.sysroot.resolve())
    builds = [Build(path, name, kit.sysroot) for path, name in zip(args.build, args.name)]
    first = builds[0]
    hashes = json.loads((REPO / "config" / VERSION / "hashes.json").read_text())
    overlays = [f"BIN/{name}.BIN" for name in ("TITLE", "CASINO", "BATTLE", "MENU", "SHOP")]
    depth = "/".join([".."] * len(first.path.relative_to(REPO).parts))
    manifest = {
        "version": VERSION, "need_gb": 3, "cwd": f"{SOURCE}/{first.path.relative_to(REPO).as_posix()}",
        "disc_files": {name: hashes["files"][name]["sha256"] for name in (VERSION, *overlays)},
        "translate": [["{PYTHON}", "setup.py", "recompile", "--version", VERSION, "--extracted", "../work/disc",
                       "--recompiler", "{RECOMPILER}"]],
        "generate": [["{PYTHON}", *kit.words(words[1:], first)] for words in first.generators],
        "commands": [], "headers": [], "units": [], "targets": [],
    }
    games: dict[str, set[str]] = {}
    for build in builds:
        games[build.name] = {target for target in build.compiles if build.of_the_game(target)}
        print(f"{build.name}: {len(games[build.name])} of {len(build.compiles)} objects come from the disc")
        add_game_objects(kit, build, manifest, games[build.name])
        add_target(kit, build, first, manifest, games[build.name])

    for name in SCRIPTS:
        path = REPO / name
        for file in ([path] if path.is_file() else path.rglob("*")):
            if "__pycache__" not in file.parts:
                kit.carry(file)
    if kit.profile:
        shutil.copyfile(kit.profile, kit.out / SOURCE / "profile.profdata")
    shutil.copytree(args.port, kit.out / "port")
    shutil.copy(Path(__file__).with_name("build_game.py"), kit.out / "build_game.py")
    for name in ("README.txt", "LEEME.txt", *(["Build the game.bat"] if args.recompiler.suffix == ".exe" else ["build.sh"])):
        shutil.copy(Path(__file__).with_name(name), kit.out / name)
    add_toolchain(kit.out, args.toolchain, args.recompiler, args.python)
    add_licenses(kit, first, args.recompiler_deps, args.license)
    (kit.out / "kit.json").write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
    check_nothing_of_the_game(kit.out, args.disc, builds, games, public_tables(kit.sysroot))
    size = sum(path.stat().st_size for path in kit.out.rglob("*") if path.is_file())
    print(f"{kit.out}: {size >> 20} MB, {len(manifest['units'])} files to compile")


if __name__ == "__main__":
    main()
