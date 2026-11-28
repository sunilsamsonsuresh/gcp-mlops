"""Check that graph runs reached LangSmith. Used by the run scripts.

Note: read_run and list_runs are deprecated (removal after 31 Jan 2027).
They still work and are much simpler than the new API, so we keep them for now.
"""

import os
import time
import warnings

# Hide the known deprecation warning for read_run and list_runs.
warnings.filterwarnings("ignore", message=r"(read_run|list_runs)\(\) is deprecated")


def tracing_is_on():
    return os.getenv("LANGSMITH_TRACING", "").lower() == "true" and bool(os.getenv("LANGSMITH_API_KEY"))


def find_trace(client, trace_id, wait_seconds=30):
    """Return the step names of one trace, or None if LangSmith does not have it.

    LangSmith needs a few seconds to process a new trace, and the steps can
    arrive after the top run. So we try again every 2 seconds, for up to
    wait_seconds, until the trace and its steps are there.
    """
    steps = None
    for _ in range(wait_seconds // 2):
        try:
            run = client.read_run(trace_id)
            steps = sorted({child.name for child in client.list_runs(trace_id=trace_id) if child.id != run.id})
            if steps:
                return steps
        except Exception:  # noqa: BLE001  (not there yet, try again)
            pass
        time.sleep(2)
    return steps


def check_traces(trace_ids):
    """Print what LangSmith has for each trace id. Returns the number found."""
    from langchain_core.tracers.langchain import wait_for_all_tracers
    from langsmith import Client

    wait_for_all_tracers()  # traces upload in the background. Wait until they are sent.
    client = Client()
    print(f"Checking LangSmith project '{os.getenv('LANGSMITH_PROJECT', 'default')}':")
    found = 0
    for trace_id in trace_ids:
        steps = find_trace(client, trace_id)
        print(f"  {trace_id}  " + ("NOT found" if steps is None else f"found, steps: {steps}"))
        found += steps is not None
    print(f"Traces found: {found} of {len(trace_ids)}")
    return found
