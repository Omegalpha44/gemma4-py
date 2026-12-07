#!/usr/bin/env python3
"""Air-gap bundle packager and security verifier for gemma4-py.

Creates ``dist/gemma4-py-airgap.zip`` containing:
  - ``gemma4/`` (all ``.py`` files + ``gemma4/bin/gemma4_native.dll`` / ``.so`` / ``.dylib``)
  - ``run_gemma4.py``
  - ``README.md`` (if present)
  - ``native/`` source files (when ``--include-source`` is passed)

Automatic verification gates:
  1. ZERO ``.exe`` files anywhere in the archive.
  2. ZERO third-party imports across all ``.py`` files (verified via AST
     against ``sys.stdlib_module_names``).
  3. Reports compressed and uncompressed bundle sizes.
"""

from __future__ import annotations

import argparse
import ast
import sys
import zipfile
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent

_NATIVE_LIB_SUFFIXES = (".dll", ".so", ".dylib")
_NATIVE_SRC_SUFFIXES = (".c", ".h", ".ps1", ".sh", ".cmake", ".md")
_NATIVE_SRC_NAMES = {"CMakeLists.txt", "Makefile"}
_LOCAL_TOP_MODULES = {"gemma4"}


def _stdlib_names() -> frozenset[str]:
    names = getattr(sys, "stdlib_module_names", None)
    if names is not None:
        return frozenset(names) | frozenset(sys.builtin_module_names)
    # Fallback for Python 3.9 (sys.stdlib_module_names was added in 3.10)
    return frozenset(sys.builtin_module_names) | frozenset(
        {
            "__future__", "argparse", "array", "ast", "codecs", "collections",
            "ctypes", "dataclasses", "enum", "functools", "heapq", "io",
            "itertools", "json", "math", "mmap", "operator", "os", "pathlib",
            "platform", "random", "re", "shutil", "statistics", "struct",
            "subprocess", "sys", "tempfile", "time", "typing", "unittest",
            "zipfile",
        }
    )


def _check_python_imports(py_files: list[tuple[Path, str]]) -> list[str]:
    """Verify every .py file uses ONLY Python stdlib + local `gemma4` imports."""
    allowed = _stdlib_names() | _LOCAL_TOP_MODULES
    violations: list[str] = []

    for src_path, arcname in py_files:
        source = src_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=arcname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top not in allowed:
                        violations.append(
                            f"{arcname}:{node.lineno}: disallowed import '{alias.name}'"
                        )
            elif isinstance(node, ast.ImportFrom):
                if node.level and node.level > 0:
                    # Relative import inside gemma4 package
                    continue
                if node.module:
                    top = node.module.split(".", 1)[0]
                    if top not in allowed:
                        violations.append(
                            f"{arcname}:{node.lineno}: disallowed from-import '{node.module}'"
                        )

    return violations


def collect_bundle_files(
    repo_root: Path,
    include_source: bool = False,
) -> list[tuple[Path, str]]:
    """Collect (source_path, archive_relative_path) pairs for the air-gap ZIP."""
    items: list[tuple[Path, str]] = []

    pkg_dir = repo_root / "gemma4"
    if not pkg_dir.is_dir():
        raise FileNotFoundError(f"Package directory not found: {pkg_dir}")

    # All Python modules inside gemma4/
    for p in sorted(pkg_dir.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        rel = p.relative_to(repo_root).as_posix()
        items.append((p, rel))

    # Native shared libraries in gemma4/bin/
    bin_dir = pkg_dir / "bin"
    if bin_dir.is_dir():
        for p in sorted(bin_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in _NATIVE_LIB_SUFFIXES:
                rel = p.relative_to(repo_root).as_posix()
                items.append((p, rel))

    # Top-level entry point
    entry = repo_root / "run_gemma4.py"
    if entry.is_file():
        items.append((entry, "run_gemma4.py"))

    # README.md if present
    readme = repo_root / "README.md"
    if readme.is_file():
        items.append((readme, "README.md"))

    # LICENSE if present
    license_file = repo_root / "LICENSE"
    if license_file.is_file():
        items.append((license_file, "LICENSE"))

    # Optional native/ source code (strictly excluding compiled binaries/objects)
    if include_source:
        native_dir = repo_root / "native"
        if native_dir.is_dir():
            for p in sorted(native_dir.rglob("*")):
                if not p.is_file():
                    continue
                if any(part in ("build", "__pycache__") for part in p.parts):
                    continue
                if p.suffix.lower() in _NATIVE_SRC_SUFFIXES or p.name in _NATIVE_SRC_NAMES:
                    rel = p.relative_to(repo_root).as_posix()
                    items.append((p, rel))

    return items


def build_bundle(
    output_path: Path,
    repo_root: Path = REPO_ROOT,
    include_source: bool = False,
) -> dict[str, object]:
    """Build and verify the air-gap ZIP bundle."""
    files = collect_bundle_files(repo_root, include_source=include_source)
    if not files:
        raise RuntimeError("No files collected for air-gap bundle")

    # Gate 1: Zero .exe files
    exe_files = [arc for _, arc in files if arc.lower().endswith(".exe")]
    if exe_files:
        raise RuntimeError(f"Security gate failed: .exe files found in bundle: {exe_files}")

    # Gate 2: Zero third-party imports in all .py files
    py_files = [(src, arc) for src, arc in files if arc.lower().endswith(".py")]
    import_violations = _check_python_imports(py_files)
    if import_violations:
        msg = "\n  ".join(import_violations)
        raise RuntimeError(f"Dependency gate failed: non-stdlib imports found:\n  {msg}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_raw = 0
    with zipfile.ZipFile(
        output_path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as zf:
        for src, arc in files:
            zf.write(src, arcname=arc)
            total_raw += src.stat().st_size

    # Post-write ZIP inspection gate
    with zipfile.ZipFile(output_path, mode="r") as zf:
        bad = [name for name in zf.namelist() if name.lower().endswith(".exe")]
        if bad:
            raise RuntimeError(f"Post-write ZIP check failed: .exe entries found: {bad}")
        entries = zf.infolist()

    zip_size = output_path.stat().st_size
    return {
        "output_path": output_path,
        "file_count": len(entries),
        "raw_bytes": total_raw,
        "zip_bytes": zip_size,
        "entries": [(e.filename, e.file_size, e.compress_size) for e in entries],
        "py_checked": len(py_files),
    }


def main(argv: Optional[list[str]] = None) -> int:
    default_out = REPO_ROOT / "dist" / "gemma4-py-airgap.zip"
    parser = argparse.ArgumentParser(
        description="Build and verify a self-contained air-gap ZIP for gemma4-py."
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=default_out,
        help=f"Output ZIP path (default: {default_out}).",
    )
    parser.add_argument(
        "--include-source",
        action="store_true",
        help="Include native/ C source and build scripts in the bundle.",
    )
    args = parser.parse_args(argv)

    report = build_bundle(
        output_path=args.output,
        repo_root=REPO_ROOT,
        include_source=args.include_source,
    )

    print(f"Air-gap bundle created: {report['output_path']}")
    print(f"  Verified Python files: {report['py_checked']} (0 third-party imports)")
    print(f"  Verified executables:  0 .exe files")
    print(f"  Total files:           {report['file_count']}")
    print(
        f"  Uncompressed size:     {report['raw_bytes']:,} B "
        f"({report['raw_bytes'] / 1024.0:.1f} KiB)"
    )
    print(
        f"  Compressed ZIP size:   {report['zip_bytes']:,} B "
        f"({report['zip_bytes'] / 1024.0:.1f} KiB)"
    )
    print("\nManifest:")
    for fname, raw_b, comp_b in report["entries"]:
        print(f"  {fname:<42} {raw_b:>9,} B  -> {comp_b:>9,} B")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
