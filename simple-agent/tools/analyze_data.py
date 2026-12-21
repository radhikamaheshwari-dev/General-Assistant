"""Analyse an uploaded CSV or XLSX file by running Python code on it in a sandbox (R12)."""
import logging
import time

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from agent import datafiles, sandbox

log = logging.getLogger("agent")


@tool(response_format="content_and_artifact")      # content = what the model reads; artifact = a note for the activity log
def analyze_data(file_name: str, code: str, config: RunnableConfig) -> tuple[str, dict]:
    """Analyse an uploaded CSV or XLSX file by running Python code on the WHOLE file. Always use this for totals, averages, counts,
    groupings, rankings, filters and any other number from a table: never add up or estimate numbers yourself.
    file_name: the name of the uploaded table. code: Python that uses these ready-made variables: df (the first sheet, a pandas
    DataFrame), sheets (dict: sheet name -> DataFrame; a CSV has one sheet called 'data'), pd (pandas), np (numpy). Use print(...) to
    show the result: only what is printed comes back. Print only what is needed (a summary, not the whole table). Allowed imports:
    math, statistics, datetime, json, re, collections, itertools, decimal, fractions. Filter with boolean masks such as df[df['x'] > 3]
    (df.query is not available). The code cannot read or write files and has no internet. If it fails you get the error message: fix the code and call the tool again."""
    thread_id = config["configurable"]["thread_id"]
    store = datafiles.get_store()
    found = store.get(thread_id, file_name)
    if not found:
        raise ValueError(f"No data file named '{file_name}' in this conversation. Data files here: {', '.join(store.names(thread_id)) or 'none'}")
    started = time.time()
    output = sandbox.run_code(code, found["data"], file_name, store.timeout, store.memory_mb)
    line = f"analyze_data: ran {len(code.splitlines())} lines of Python on {file_name} in the sandbox ({time.time() - started:.1f} s)"
    log.info(line)
    return output, {"log": line}