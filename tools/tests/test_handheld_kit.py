"""The kit that builds the handheld's game on a player's PC (tools/portmaster/kit)."""
import hashlib
import importlib.util
import struct
import sys
import tempfile
import unittest
from pathlib import Path

KIT = Path(__file__).resolve().parents[1] / "portmaster" / "kit"


def load(name):
    spec = importlib.util.spec_from_file_location(name, KIT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build_game = load("build_game")
make_kit = load("make_kit")
SECTOR = 2048


def record(name, sector, size):
    name = name.encode()
    length = 33 + len(name) + (len(name) + 1) % 2
    data = bytearray(length)
    data[0] = length
    struct.pack_into("<I", data, 2, sector)
    struct.pack_into("<I", data, 10, size)
    data[32] = len(name)
    data[33:33 + len(name)] = name
    return bytes(data)


def small_disc(files):
    """An image with GAME.ELF in the root and the rest in BIN."""
    image = bytearray(SECTOR * 40)
    image[16 * SECTOR + 1:16 * SECTOR + 6] = b"CD001"
    image[16 * SECTOR + 156:16 * SECTOR + 190] = record("\0", 20, 2 * SECTOR)[:34]
    # The folder is in the root's second sector: records never cross one.
    image[20 * SECTOR:20 * SECTOR + 48] = record("GAME.ELF;1", 30, len(files["GAME.ELF"])).ljust(48, b"\0")
    folder = record("BIN", 25, SECTOR)
    image[21 * SECTOR:21 * SECTOR + len(folder)] = folder
    inside = record("A.BIN;1", 31, len(files["BIN/A.BIN"]))
    image[25 * SECTOR:25 * SECTOR + len(inside)] = inside
    image[30 * SECTOR:30 * SECTOR + len(files["GAME.ELF"])] = files["GAME.ELF"]
    image[31 * SECTOR:31 * SECTOR + len(files["BIN/A.BIN"])] = files["BIN/A.BIN"]
    return bytes(image)


class DiscTest(unittest.TestCase):
    files = {"GAME.ELF": b"program" * 40, "BIN/A.BIN": b"overlay" * 9}

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.iso = self.folder / "game.iso"
        self.iso.write_bytes(small_disc(self.files))
        self.manifest = {"version": "TEST", "disc_files": {
            name: hashlib.sha256(data).hexdigest() for name, data in self.files.items()}}
        self.text = build_game.TEXTS["en"]

    def test_reads_files_of_root_and_folder(self):
        build_game.read_disc(self.iso, self.manifest, self.folder / "out", self.text)
        for name, data in self.files.items():
            self.assertEqual((self.folder / "out" / name).read_bytes(), data)

    def test_refuses_an_altered_file(self):
        self.manifest["disc_files"]["BIN/A.BIN"] = "0" * 64
        with self.assertRaisesRegex(build_game.Stop, "BIN/A.BIN"):
            build_game.read_disc(self.iso, self.manifest, self.folder / "out", self.text)
        self.assertFalse((self.folder / "out/BIN/A.BIN").exists())

    def test_refuses_another_disc_and_what_is_no_disc(self):
        self.manifest["disc_files"] = {"OTHER.ELF": "0" * 64}
        with self.assertRaises(build_game.Stop):
            build_game.read_disc(self.iso, self.manifest, self.folder / "out", self.text)
        self.iso.write_bytes(b"not a disc" * 5000)
        with self.assertRaises(build_game.Stop):
            build_game.read_disc(self.iso, self.manifest, self.folder / "out", self.text)


class CompileTest(unittest.TestCase):
    """compile_unit with a small Python program in place of the compiler."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.tools = build_game.Tools({"cwd": "."}, self.folder / "log.txt", build_game.TEXTS["en"])
        self.tools.cwd = self.folder

    def unit(self, program, **extra):
        manifest = {"commands": [["{PYTHON}", "-c", program, "{SRC}", "{OUT}"]]}
        return manifest, {"command": 0, "src": "u/batch.cpp", "out": "o/batch.o", "cost": 1, **extra}

    def test_writes_the_batch_and_keeps_what_is_done(self):
        copy = "import sys; open(sys.argv[2], 'w').write(open(sys.argv[1]).read())"
        manifest, unit = self.unit(copy, parts=["a.cpp", "b.cpp"])
        build_game.compile_unit(self.tools, manifest, unit)
        target = self.folder / "o/batch.o"
        self.assertEqual(target.read_text(), '#include "a.cpp"\n#include "b.cpp"\n')
        target.write_text("done before")
        build_game.compile_unit(self.tools, manifest, unit)
        self.assertEqual(target.read_text(), "done before")

    def test_a_failure_leaves_no_object_and_is_logged(self):
        fail = "import sys; open(sys.argv[2], 'w').write('half'); print('what went wrong'); sys.exit(3)"
        manifest, unit = self.unit(fail)
        with self.assertRaises(build_game.Stop):
            build_game.compile_unit(self.tools, manifest, unit)
        self.assertFalse((self.folder / "o/batch.o").exists())
        self.assertIn("what went wrong", (self.folder / "log.txt").read_text())


class MakeKitTest(unittest.TestCase):
    def test_command_keeps_flags_and_drops_dependency_files(self):
        command, source = make_kit.compile_command(
            "/x/bin/clang++ -O2 -MD -MT a.o -MF a.o.d -o a.o -c /repo/a.cpp".split())
        self.assertEqual(source, "/repo/a.cpp")
        self.assertEqual(command, ["{CLANG}", "-stdlib=libstdc++", "--rtlib=libgcc", "-O2", "-o", "{OUT}", "-c", "{SRC}", "-w"])

    def test_gate_finds_a_copy_at_any_alignment(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            program = bytes(hashlib.sha256(bytes([n])).digest()[0] for n in range(256)) * 2
            (folder / "disc/BIN").mkdir(parents=True)
            (folder / "disc" / make_kit.VERSION).write_bytes(program)
            (folder / "kit").mkdir()
            (folder / "kit/clean.txt").write_bytes(b"nothing of the disc here " * 20)
            make_kit.check_nothing_of_the_game(folder / "kit", folder / "disc", [], {})
            (folder / "kit/leak.bin").write_bytes(b"xyz" + program[41:141])
            with self.assertRaises(SystemExit):
                make_kit.check_nothing_of_the_game(folder / "kit", folder / "disc", [], {})


if __name__ == "__main__":
    unittest.main()
