"""RWKV XML tool envelope v1. JSON values inside tags are preserved exactly.

No general XML parsing, entity expansion, repair, or arbitrary text extraction.
The canonical form is one <tool_call>{"name":...,"arguments":...}</tool_call>
per call. The plural array envelope and OpenAI function wrapper are accepted on
input because the base model already generates them; the template emits singular.
"""
import json
import math
import re
from jsonschema import Draft202012Validator

MAX_BYTES = 1024 * 1024
MAX_CALLS = 16
MAX_DEPTH = 100

_LINE_RE = re.compile(r"[^\n]*\n|[^\n]+")
_INCOMPLETE_ESC_RE = re.compile(r"u[0-9a-fA-F]{0,3}$")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON float: {text}")
    return value


def check_depth(value, max_depth=MAX_DEPTH):
    stack = [(value, 0)]
    while stack:
        cur, depth = stack.pop()
        if depth > max_depth:
            raise ValueError(f"JSON nesting exceeds {max_depth}")
        if isinstance(cur, dict):
            for v in cur.values():
                if isinstance(v, (dict, list)):
                    stack.append((v, depth + 1))
        elif isinstance(cur, list):
            for v in cur:
                if isinstance(v, (dict, list)):
                    stack.append((v, depth + 1))


def _is_incomplete_json(text, exc):
    if exc.pos >= len(text):
        return True
    if "Unterminated string" in exc.msg:
        return True
    tail = text[exc.pos:]
    if exc.msg == "Expecting value":
        if tail == "-" or any(lit.startswith(tail) for lit in ("true", "false", "null")):
            return True
    if exc.pos > 0 and text[exc.pos - 1].isdigit() and tail in (".", "e", "E", "e+", "e-", "E+", "E-"):
        return True
    if "escape" in exc.msg.lower() and exc.pos > 0 and text[exc.pos - 1] == "\\" and _INCOMPLETE_ESC_RE.fullmatch(tail):
        return True
    return False


DECODER = json.JSONDecoder(
    object_pairs_hook=unique_object,
    parse_constant=reject_constant,
    parse_float=finite_float,
)


def _fence_run(stripped: str):
    """Return (char, length, rest) if `stripped` starts with a >=3 CommonMark fence marker."""
    if not stripped or stripped[0] not in ("`", "~"):
        return None
    ch = stripped[0]
    n = 0
    while n < len(stripped) and stripped[n] == ch:
        n += 1
    if n < 3:
        return None
    return ch, n, stripped[n:]


def call_start(text, *, partial=False):
    """Find a call envelope at a line boundary, outside Markdown code fences.

    Native OpenAI messages can contain prose followed by tool calls. Tags inside
    inline prose or fenced examples remain text. In streams withhold a partial
    opening tag at the beginning of a line until it becomes unambiguous.
    """
    fence = None  # (char, length)
    tags = ("<tool_call>", "<tool_calls>")
    for match in _LINE_RE.finditer(text):
        line = match.group(0)
        offset = match.start()
        stripped = line.lstrip(" \t")
        run = _fence_run(stripped)
        if run is not None:
            ch, length, rest = run
            rest_clean = rest.rstrip("\r\n")
            if fence is None:
                # CommonMark: backtick fence info string cannot contain backticks (excludes inline ```foo```).
                if not (ch == "`" and "`" in rest_clean):
                    fence = (ch, length)
            elif fence[0] == ch and length >= fence[1] and rest_clean.strip(" \t") == "":
                fence = None
        elif fence is None and (
            stripped.startswith(tags)
            or (partial and stripped and any(tag.startswith(stripped) for tag in tags))
        ):
            return offset + len(line) - len(stripped)
    return None


def strict_json(text):
    try:
        value = json.loads(
            text,
            object_pairs_hook=unique_object,
            parse_constant=reject_constant,
            parse_float=finite_float,
        )
    except RecursionError:
        raise ValueError(f"JSON nesting exceeds {MAX_DEPTH}") from None
    check_depth(value)
    return value


def normalize_call(value, tools, choice="auto"):
    if not isinstance(value, dict):
        raise ValueError("Expected a function object")
    if "function" in value:
        if set(value) - {"type", "function", "id"} or value.get("type", "function") != "function":
            raise ValueError("Invalid function wrapper")
        value = value["function"]
    if not isinstance(value, dict) or set(value) != {"name", "arguments"}:
        raise ValueError("Expected name and arguments")
    name, args = value["name"], value["arguments"]
    if not isinstance(name, str) or name not in tools or choice == "none":
        raise ValueError("Tool is not allowed")
    if isinstance(choice, dict) and choice.get("function", {}).get("name") != name:
        raise ValueError("Named tool choice mismatch")
    if isinstance(args, str):
        args = strict_json(args)
    if not isinstance(args, dict):
        raise ValueError("Arguments must be an object")
    Draft202012Validator(tools[name]).validate(args)
    return {"name": name, "arguments": args}


def parse_xml_calls(text, tools, choice="auto", *, partial=False):
    """Return (complete calls, consumed chars). Only a whole XML call sequence.

    In partial mode, an unfinished final frame is withheld. Invalid complete
    frames raise; no unclosed JSON or closing tag is repaired. JSONDecoder finds
    the JSON boundary, so literal closing tags inside strings are safe.
    """
    if len(text.encode("utf-8")) > MAX_BYTES:
        raise ValueError("Tool response exceeds 1 MiB")
    calls, cursor = [], 0
    while cursor < len(text):
        start = cursor
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if cursor == len(text):
            break
        opening = next((tag for tag in ("<tool_call>", "<tool_calls>") if text.startswith(tag, cursor)), None)
        if opening is None:
            if partial and any(tag.startswith(text[cursor:]) for tag in ("<tool_call>", "<tool_calls>")):
                return calls, start
            raise ValueError("Expected only XML tool-call envelopes")
        cursor += len(opening)
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        try:
            value, end = DECODER.raw_decode(text, cursor)
        except RecursionError:
            raise ValueError(f"JSON nesting exceeds {MAX_DEPTH}") from None
        except json.JSONDecodeError as exc:
            if partial and (cursor == len(text) or _is_incomplete_json(text, exc)):
                return calls, start
            raise ValueError("Incomplete or invalid JSON payload") from None
        check_depth(value)
        closing = "</tool_calls>" if opening == "<tool_calls>" else "</tool_call>"
        cursor = end
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if not text.startswith(closing, cursor):
            if partial and closing.startswith(text[cursor:]):
                return calls, start
            raise ValueError("Missing XML closing tag")
        cursor += len(closing)
        batch = value if opening == "<tool_calls>" else [value]
        if not isinstance(batch, list) or not batch or len(calls) + len(batch) > MAX_CALLS:
            raise ValueError("Expected 1–16 tool calls")
        # Validate an entire plural frame before exposing any of its calls.
        calls.extend([normalize_call(item, tools, choice) for item in batch])
    if not calls and not partial:
        raise ValueError("No XML calls")
    return calls, cursor
