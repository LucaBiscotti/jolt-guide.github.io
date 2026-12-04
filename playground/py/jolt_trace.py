"""Run a Jolt spec step by step, tracing what each spec key reads and writes.

Browser copy of ``nifi_assistant/jolt/engine.py`` (nifi-assistant) with English messages, used by the
JOLT Guide Playground through Pyodide. The Jolt engine itself is **jolt-py** (module ``pyjolt``,
Apache-2.0, https://github.com/sthitaprajnas/pyjolt): a Python port of Bazaarvoice Jolt, the library
used by NiFi.

Trace records, for every step: ``{"spec": [...], "input": [...], "output": [...]}``
* ``spec``: path of the key inside the operation's spec;
* ``input``: path in the step input selected by that key (None for values added from nothing);
* ``output``: path in the step output where the value was written (None if removed / intermediate).
For ``shift`` the trace is exact (hooked into jolt-py's matching); for the other operations the spec
keys are compared with the JSON before and after the step.
"""
from __future__ import annotations

import copy
import json
import re
import threading
from contextlib import contextmanager
from typing import Any

from pyjolt.chainr import _OPERATIONS
from pyjolt.exceptions import PyJoltError
from pyjolt.transforms.shift import Shift, _CompositeSpec, _LeafSpec

# Valori della proprietà "Jolt Transformation DSL" di JoltTransformJSON/JoltTransformRecord
DSL = {
    "jolt-transform-chain": "Chain",
    "jolt-transform-shift": "Shift",
    "jolt-transform-default": "Default",
    "jolt-transform-remove": "Remove",
    "jolt-transform-cardinality": "Cardinality",
    "jolt-transform-sort": "Sort",
    "jolt-transform-modify-overwrite": "Modify - Overwrite",
    "jolt-transform-modify-default": "Modify - Default",
    "jolt-transform-modify-define": "Modify - Define",
}
_DSL_OPERATION = {
    "jolt-transform-shift": "shift",
    "jolt-transform-default": "default",
    "jolt-transform-remove": "remove",
    "jolt-transform-cardinality": "cardinality",
    "jolt-transform-sort": "sort",
    "jolt-transform-modify-overwrite": "modify-overwrite-beta",
    "jolt-transform-modify-default": "modify-default-beta",
    "jolt-transform-modify-define": "modify-define-beta",
}
MAX_DIFF = 2000


class JoltSpecError(ValueError):
    def __init__(self, message: str, step: int | None = None):
        super().__init__(message)
        self.step = step


def normalize_dsl(dsl: str | None) -> str:
    """Accetta 'chain', 'Shift', 'jolt-transform-shift', 'Modify - Overwrite'..."""
    if not dsl:
        return "jolt-transform-chain"
    d = dsl.strip()
    if d in DSL:
        return d
    low = d.lower().replace(" ", "")
    for key, label in DSL.items():
        if low in (key.removeprefix("jolt-transform-"), label.lower().replace(" ", "")):
            return key
    raise JoltSpecError(f"Unknown DSL: {dsl!r}. Allowed values: {', '.join(DSL)}")


def to_chain(spec: Any, dsl: str | None = None) -> list[dict[str, Any]]:
    """Riporta qualsiasi DSL alla forma di catena [{operation, spec}, ...]."""
    d = normalize_dsl(dsl)
    if d == "jolt-transform-chain":
        if isinstance(spec, dict) and "operation" in spec:
            spec = [spec]  # una sola operazione scritta senza le parentesi quadre
        if not isinstance(spec, list):
            raise JoltSpecError("With the Chain DSL the spec must be an array of operations: [{\"operation\": ..., \"spec\": {...}}]")
        for i, op in enumerate(spec):
            if not isinstance(op, dict) or "operation" not in op:
                raise JoltSpecError(f"Operation {i + 1}: the \"operation\" key is missing", i)
        return spec
    entry: dict[str, Any] = {"operation": _DSL_OPERATION[d]}
    if spec is not None:
        entry["spec"] = spec
    return [entry]


# ------------------------------------------------------------------ tracciamento shift
_local = threading.local()


def _data_path(walked_path) -> list[str]:
    # i primi due passi sono la radice fittizia di jolt-py: quella di Shift.apply e quella del nodo radice
    return [str(s.matched_element.raw_key) for s in list(walked_path)[2:]]


def _record(node, input_key, input_value, walked_path, leaf: bool) -> None:
    tracer = getattr(_local, "tracer", None)
    if tracer is None or id(node) not in tracer["index"]:
        return
    try:
        level = node.path_element.match(input_key, walked_path)
        if level is None:
            return
        spec_path = tracer["index"][id(node)]
        raw = node.path_element.raw_key
        # @, $, # e @(...) a sinistra non scendono di un livello: il dato è il nodo corrente
        here = _data_path(walked_path)
        src = here if raw[:1] in "@$#" else here + [str(input_key)]
        if not leaf:
            tracer["records"].append({"spec": spec_path, "input": src, "output": None})
            return
        walked_path.add(input_value, level)
        try:
            outs = [w.evaluate(walked_path) for w in node.writers]
        finally:
            walked_path.remove_last()
        for out in outs or [None]:
            out = list(out)[1:] if out else None
            tracer["records"].append({"spec": spec_path, "input": src, "output": out})
            if len(tracer["records"]) > tracer["limit"]:
                tracer["records"].pop()
                return
    except Exception:  # la traccia non deve mai rompere la trasformazione
        pass


def _patch() -> None:
    if getattr(_LeafSpec.apply, "_nifi_traced", False):
        return
    orig_leaf, orig_comp = _LeafSpec.apply, _CompositeSpec.apply

    def leaf_apply(self, input_key, input_value, walked_path, output, ctx):
        _record(self, input_key, input_value, walked_path, leaf=True)
        return orig_leaf(self, input_key, input_value, walked_path, output, ctx)

    def comp_apply(self, input_key, input_value, walked_path, output, ctx):
        _record(self, input_key, input_value, walked_path, leaf=False)
        return orig_comp(self, input_key, input_value, walked_path, output, ctx)

    leaf_apply._nifi_traced = True
    _LeafSpec.apply, _CompositeSpec.apply = leaf_apply, comp_apply


def _index_spec(node, path: list[str], index: dict[int, list[str]]) -> None:
    children = [*getattr(node, "special_children", []), *getattr(node, "literal_children", {}).values(),
                *getattr(node, "computed_children", [])]
    for child in children:
        p = path + [child.path_element.raw_key]
        index[id(child)] = p
        if isinstance(child, _CompositeSpec):
            _index_spec(child, p, index)


@contextmanager
def _tracing(shift: Shift, limit: int):
    _patch()
    index: dict[int, list[str]] = {}
    _index_spec(shift._root, [], index)
    _local.tracer = {"index": index, "records": [], "limit": limit}
    try:
        yield _local.tracer["records"]
    finally:
        _local.tracer = None


# ------------------------------------------------------------------ altre operazioni
_SPECIAL = re.compile(r"^[@$#&^=(]")


def _key_matches(pattern: str, key: str) -> bool:
    pattern = pattern.removesuffix("[]")
    if not pattern or _SPECIAL.match(pattern):
        return False
    for alt in pattern.split("|"):
        rx = ".*".join(re.escape(part) for part in alt.split("*"))
        if re.fullmatch(rx, key):
            return True
    return False


_NO = object()


def _child(node: Any, key: str) -> Any:
    if isinstance(node, dict):
        return node.get(key, _NO)
    if isinstance(node, list) and key.isdigit() and int(key) < len(node):
        return node[int(key)]
    return _NO


def _keys(node: Any) -> list[str]:
    if isinstance(node, dict):
        return [str(k) for k in node]
    if isinstance(node, list):
        return [str(i) for i in range(len(node))]
    return []


def _match_generic(spec: Any, spath: list[str], before: Any, after: Any, dpath: list[str], out: list) -> None:
    if not isinstance(spec, dict):
        return
    keys = list(dict.fromkeys(_keys(before) + _keys(after)))
    for skey, sub in spec.items():
        for dk in keys:
            if not _key_matches(str(skey), dk):
                continue
            b, a = _child(before, dk), _child(after, dk)
            out.append({"spec": spath + [str(skey)], "input": dpath + [dk] if b is not _NO else None,
                        "output": dpath + [dk] if a is not _NO else None})
            if isinstance(sub, dict):
                _match_generic(sub, spath + [str(skey)], None if b is _NO else b, None if a is _NO else a,
                               dpath + [dk], out)


def diff(before: Any, after: Any, path: list[str] | None = None, out: list | None = None) -> list[dict]:
    """Differenze strutturali: [{path, kind: added|removed|changed}]."""
    path = path or []
    out = [] if out is None else out
    if len(out) >= MAX_DIFF:
        return out
    if isinstance(before, dict) and isinstance(after, dict) or isinstance(before, list) and isinstance(after, list):
        bk, ak = _keys(before), _keys(after)
        for k in dict.fromkeys(bk + ak):
            b, a = _child(before, k), _child(after, k)
            if a is _NO:
                out.append({"path": path + [k], "kind": "removed"})
            elif b is _NO:
                out.append({"path": path + [k], "kind": "added"})
            else:
                diff(b, a, path + [k], out)
    elif before != after or type(before) is not type(after):
        out.append({"path": path, "kind": "changed"})
    return out


# ------------------------------------------------------------------ esecuzione
def _build(entry: dict, i: int):
    op = str(entry.get("operation"))
    klass = _OPERATIONS.get(op)
    if klass is None:
        raise JoltSpecError(f"Operation {i + 1}: unknown operation '{op}'. Allowed: shift, default, remove, sort, "
                            "cardinality, modify-overwrite-beta, modify-default-beta, modify-define-beta", i)
    try:
        return klass(entry.get("spec", {}))
    except (PyJoltError, ValueError, TypeError, KeyError) as e:
        raise JoltSpecError(f"Operation {i + 1} ({op}): invalid spec: {e}", i) from e


def transform(spec: Any, data: Any, dsl: str | None = None) -> Any:
    """Esegue lo spec e restituisce solo il risultato (come JoltTransformJSON)."""
    res = run(spec, data, dsl, trace=False)
    if res["error"]:
        raise JoltSpecError(res["error"]["message"], res["error"]["step"])
    return res["output"]


def run(spec: Any, data: Any, dsl: str | None = None, trace: bool = True, trace_limit: int = 5000) -> dict:
    """Esegue la catena un passo alla volta.

    Restituisce ``{"steps": [{operation, input, output, trace, diff}], "output", "error"}``;
    in caso di errore ``output`` è None, ``error`` = ``{"message", "step"}`` e ``steps`` contiene i
    passi eseguiti fino a lì.
    """
    result: dict[str, Any] = {"steps": [], "output": None, "error": None, "operations": []}
    try:
        chain = to_chain(spec, dsl)
    except JoltSpecError as e:
        result["error"] = {"message": str(e), "step": e.step}
        return result
    result["operations"] = [str(e.get("operation")) for e in chain]
    current = copy.deepcopy(data)
    for i, entry in enumerate(chain):
        op = str(entry.get("operation"))
        step: dict[str, Any] = {"operation": op, "input": current, "output": None, "trace": [], "diff": []}
        result["steps"].append(step)
        try:
            t = _build(entry, i)
            before = copy.deepcopy(current)
            if isinstance(t, Shift) and trace:
                with _tracing(t, trace_limit) as records:
                    after = t.apply(before)
                step["trace"] = records
            else:
                after = t.apply(before)
            after = json.loads(json.dumps(after))  # solo tipi JSON, nessun riferimento condiviso
        except JoltSpecError as e:
            result["error"] = {"message": str(e), "step": i}
            return result
        except Exception as e:  # noqa: BLE001 - errori di jolt-py sui dati
            result["error"] = {"message": f"Operation {i + 1} ({op}): {type(e).__name__}: {e}", "step": i}
            return result
        step["output"] = after
        if trace and not isinstance(t, Shift):
            records: list = []
            _match_generic(entry.get("spec"), [], current, after, [], records)
            step["trace"] = records[:trace_limit]
            step["diff"] = diff(current, after)
        current = after
    result["output"] = current
    return result


# ------------------------------------------------------------------ browser entry point
def _parse(text, what: str):
    if text is None or (isinstance(text, str) and not text.strip()):
        return None, None
    try:
        return json.loads(text), None
    except json.JSONDecodeError as e:
        return None, f"{what}: invalid JSON at line {e.lineno}, column {e.colno}: {e.msg}"


def api_run(dsl: str, spec_text: str, input_text: str, expected_text: str = "") -> str:
    """Same contract as Jolt Studio's POST /api/run, returned as a JSON string."""
    empty = {"steps": [], "output": None, "operations": []}
    spec, err = _parse(spec_text, "Spec")
    if err:
        return json.dumps({**empty, "error": {"message": err, "step": None, "where": "spec"}})
    data, err = _parse(input_text, "Input")
    if err:
        return json.dumps({**empty, "error": {"message": err, "step": None, "where": "input"}})
    if spec is None:
        return json.dumps({**empty, "error": {"message": "Empty spec", "step": None, "where": "spec"}})
    res = run(spec, data, dsl)
    if res["error"]:
        res["error"]["where"] = "spec"
    if expected_text and expected_text.strip():
        expected, err = _parse(expected_text, "Expected output")
        res["expected"] = {"error": err} if err else {"match": res["error"] is None and res["output"] == expected}
    return json.dumps(res)
