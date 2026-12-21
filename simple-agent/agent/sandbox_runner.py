"""The program that runs INSIDE the sandbox (R12). agent/sandbox.py starts it as a separate process:

    python -I sandbox_runner.py <folder> <data file name>

The folder holds the uploaded file and the code to run (code.py). This program loads the table with pandas, checks the code, then runs it
with `df` (the first sheet), `sheets` (every sheet), `pd` and `np` ready, and a short list of allowed builtins and modules.
Whatever the code prints is the answer. If anything is wrong it prints one plain line to stderr and exits with 1.

Protection, in layers: (1) the code is checked before it runs (no files, no dunder tricks, no pandas/numpy file readers or writers),
(2) it runs with a small set of builtins and an import allow-list, (3) the process has a CPU limit, a memory limit and may not write files,
(4) the network is switched off, (5) the parent adds a wall-clock timeout and an empty environment. This is sensible hardening for code
a model wrote, NOT a perfect jail against a determined attacker: for a public service, also run it in a container (see README).
"""
import ast
import builtins
import resource
import signal
import socket
import sys
from pathlib import Path

ALLOWED_MODULES = {"pandas", "numpy", "math", "statistics", "datetime", "json", "re", "collections", "itertools",
                   "decimal", "fractions", "functools", "string", "calendar", "operator"}

# Names that open the door to files, code generation or the interpreter itself.
BANNED_NAMES = {"open", "exec", "eval", "compile", "input", "breakpoint", "getattr", "setattr", "delattr", "globals", "locals",
                "vars", "dir", "help", "exit", "quit", "memoryview", "classmethod", "staticmethod", "property", "super", "object"}
# Attributes: file readers/writers of pandas and numpy, and ways to reach os/sys/io through them.
BANNED_ATTRS = {"save", "savez", "savez_compressed", "savetxt", "load", "loadtxt", "genfromtxt", "fromfile", "tofile", "fromregex",
                "memmap", "DataSource", "lib", "ctypeslib", "f2py", "testing", "io", "compat", "util", "api", "eval", "query",
                "system", "popen", "environ", "modules", "builtins", "sys", "os", "subprocess", "open", "read", "write", "dump", "dumps_to_file",
                "ExcelWriter", "ExcelFile", "HDFStore", "format_map", "mro", "style", "plotting", "plot"}
SAFE_TO = {"to_string", "to_dict", "to_list", "to_numpy", "to_frame", "to_datetime", "to_numeric", "to_timedelta", "to_period",
           "to_timestamp", "to_series", "to_pydatetime", "to_records", "tolist"}

SAFE_BUILTINS = ["abs", "all", "any", "bool", "bytes", "callable", "chr", "dict", "divmod", "enumerate", "filter", "float", "format",
                 "frozenset", "hasattr", "hash", "int", "isinstance", "issubclass", "iter", "len", "list", "map", "max", "min", "next",
                 "ord", "pow", "print", "range", "repr", "reversed", "round", "set", "slice", "sorted", "str", "sum", "tuple", "type", "zip",
                 "Exception", "ValueError", "TypeError", "KeyError", "IndexError", "ZeroDivisionError", "StopIteration", "ArithmeticError",
                 "AttributeError", "NameError", "RuntimeError", "AssertionError", "NotImplementedError", "OverflowError",
                 "__build_class__"]


def fail(message: str):
    print(message, file=sys.stderr)
    sys.exit(1)


def check(tree: ast.AST):
    """Refuse code that reaches for files, the interpreter or modules that are not on the list."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_MODULES:
                    fail(f"Not allowed: import {alias.name}. Allowed modules: {', '.join(sorted(ALLOWED_MODULES))}.")
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] not in ALLOWED_MODULES:
                fail(f"Not allowed: from {node.module} import ... Allowed modules: {', '.join(sorted(ALLOWED_MODULES))}.")
        elif isinstance(node, ast.Name):
            if node.id in BANNED_NAMES or node.id.startswith("__"):
                fail(f"Not allowed: the name '{node.id}' (line {node.lineno}). The code may only calculate on the table (df, sheets).")
        elif isinstance(node, ast.Attribute):
            a = node.attr
            if a.startswith("_") or a in BANNED_ATTRS or a.startswith("read_") or (a.startswith("to_") and a not in SAFE_TO):
                fail(f"Not allowed: '.{a}' (line {node.lineno}). Reading or writing files and similar calls are blocked; use df and sheets.")


def limit_the_process(cpu_seconds: int, memory_mb: int):
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))             # too much computing: the process is stopped
    resource.setrlimit(resource.RLIMIT_AS, (memory_mb * 1024 * 1024, memory_mb * 1024 * 1024))   # too much memory: MemoryError
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))                               # writing a file fails

    def no_network(*args, **kwargs):
        raise OSError("The network is switched off in the sandbox")
    socket.socket = no_network
    socket.create_connection = no_network
    socket.getaddrinfo = no_network


def main():
    folder, data_name, cpu_seconds, memory_mb = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    code = (folder / "code.py").read_text()
    try:
        tree = ast.parse(code, "<analysis>")
    except SyntaxError as e:
        fail(f"SyntaxError: {e.msg} (line {e.lineno})")
    check(tree)

    import numpy as np
    import pandas as pd
    path = folder / data_name
    if data_name.lower().endswith(".csv"):
        try:
            sheets = {"data": pd.read_csv(path, encoding="utf-8-sig")}
        except UnicodeDecodeError:
            sheets = {"data": pd.read_csv(path, encoding="latin-1")}
    else:
        sheets = pd.read_excel(path, sheet_name=None)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)
    pd.set_option("display.max_rows", 100)

    real_import = builtins.__import__

    def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name.split(".")[0] not in ALLOWED_MODULES:
            raise ImportError(f"Not allowed: import {name}")
        return real_import(name, globals, locals, fromlist, level)

    safe = {n: getattr(builtins, n) for n in SAFE_BUILTINS}
    safe["__import__"] = safe_import
    scope = {"__builtins__": safe, "__name__": "analysis", "pd": pd, "np": np, "df": next(iter(sheets.values())), "sheets": sheets}
    limit_the_process(cpu_seconds, memory_mb)
    try:
        exec(compile(tree, "<analysis>", "exec"), scope)
    except BaseException as e:                                       # also SystemExit, MemoryError, ...
        line, tb = None, e.__traceback__
        while tb:
            if tb.tb_frame.f_code.co_filename == "<analysis>":
                line = tb.tb_lineno
            tb = tb.tb_next
        reason = "MemoryError: the code needed too much memory" if isinstance(e, MemoryError) else f"{type(e).__name__}: {e}"
        fail(reason + (f" (line {line})" if line else ""))
    sys.stdout.flush()


main()