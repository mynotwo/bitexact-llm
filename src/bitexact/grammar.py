"""Deterministic incremental JSON / JSON-Schema / OpenAI Tool-Calling constraints (zero torch at import)."""

import hashlib
import json

_WS = frozenset(" \t\r\n")
_DIGITS = frozenset("0123456789")
_HEX = frozenset("0123456789abcdefABCDEF")
_VOCAB_CACHE = {}


def _canonical_spec_bytes(spec):
    return json.dumps(spec, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _parse_number(s, i, n):
    if i < n and s[i] == "-":
        i += 1
        if i >= n:
            return None, "partial"
    if i >= n:
        return None, "partial"
    if s[i] == "0":
        i += 1
        if i < n and s[i] in _DIGITS:
            return None, "invalid"
    elif s[i] in "123456789":
        i += 1
        while i < n and s[i] in _DIGITS:
            i += 1
    else:
        return None, "invalid"
    if i < n and s[i] == ".":
        i += 1
        if i >= n:
            return None, "partial"
        if s[i] not in _DIGITS:
            return None, "invalid"
        while i < n and s[i] in _DIGITS:
            i += 1
    if i < n and s[i] in "eE":
        i += 1
        if i >= n:
            return None, "partial"
        if s[i] in "+-":
            i += 1
            if i >= n:
                return None, "partial"
        if s[i] not in _DIGITS:
            return None, "invalid"
        while i < n and s[i] in _DIGITS:
            i += 1
    if i >= n:
        return None, "partial"
    return i, "ok"


def _parse_string(s, i, n):
    """Parse JSON string starting at opening quote index `i`; returns (end_idx, unescaped_str, state)."""
    i += 1
    chars = []
    while i < n:
        ch = s[i]
        if ch == '"':
            return i + 1, "".join(chars), "ok"
        if ord(ch) < 0x20:
            return None, None, "invalid"
        if ch == "\\":
            i += 1
            if i >= n:
                return None, "".join(chars), "partial"
            esc = s[i]
            if esc in ('"', "\\", "/", "b", "f", "n", "r", "t"):
                chars.append({"b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}.get(esc, esc))
                i += 1
            elif esc == "u":
                if i + 4 >= n:
                    for h in s[i + 1 : n]:
                        if h not in _HEX:
                            return None, None, "invalid"
                    return None, "".join(chars), "partial"
                hex4 = s[i + 1 : i + 5]
                if any(h not in _HEX for h in hex4):
                    return None, None, "invalid"
                chars.append(chr(int(hex4, 16)))
                i += 5
            else:
                return None, None, "invalid"
        else:
            chars.append(ch)
            i += 1
    return None, "".join(chars), "partial"


def json_prefix_info(text):
    """Incrementally scan a JSON object prefix.

    Returns dict(status='complete'|'partial'|'invalid', expected=set[str], keys=list[str], last_key=str|None).
    """
    n = len(text)
    i = 0
    while i < n and text[i] in _WS:
        i += 1
    if i >= n:
        return {"status": "partial", "expect": "ROOT", "root_keys": [], "active_key": None}
    if text[i] != "{":
        return {"status": "invalid", "expect": "NONE", "root_keys": [], "active_key": None}

    stack = ["OBJ_START"]
    i += 1
    root_keys = []
    root_vals = {}
    active_key = None
    partial_key = None
    partial_val = None
    partial_val_kind = None
    root_val_kind = None
    expect_val = False

    def _ret(status, expect):
        return {
            "status": status,
            "expect": expect,
            "root_keys": root_keys,
            "root_vals": root_vals,
            "active_key": active_key,
            "partial_key": partial_key,
            "partial_val": partial_val,
            "partial_val_kind": partial_val_kind,
            "val_kind": root_val_kind,
        }

    while i < n:
        if not stack:
            while i < n and text[i] in _WS:
                i += 1
            if i < n:
                return _ret("invalid", "EOF")
            return _ret("complete", "EOF")

        while i < n and text[i] in _WS:
            i += 1
        if i >= n:
            break

        top = stack[-1]
        if expect_val:
            ch = text[i]
            if ch == "{":
                if len(stack) == 1:
                    root_val_kind = "object"
                expect_val = False
                stack.append("OBJ_START")
                i += 1
            elif ch == "[":
                if len(stack) == 1:
                    root_val_kind = "array"
                expect_val = False
                stack.append("ARR_START")
                i += 1
            elif ch == '"':
                if len(stack) == 1:
                    root_val_kind = "string"
                end_i, val_str, st = _parse_string(text, i, n)
                if st == "partial":
                    if len(stack) == 1:
                        partial_val = val_str
                        partial_val_kind = "string"
                    return _ret("partial", "STR")
                if st != "ok":
                    return _ret("invalid", "NONE")
                i = end_i
                expect_val = False
                stack[-1] = "OBJ_COMMA" if top == "OBJ_VAL" else "ARR_COMMA"
                if len(stack) == 1:
                    if active_key is not None:
                        root_vals[active_key] = val_str
                    active_key = None
                    root_val_kind = None
            elif ch in ("t", "f", "n"):
                lit = {"t": "true", "f": "false", "n": "null"}[ch]
                if len(stack) == 1:
                    root_val_kind = "null" if ch == "n" else "boolean"
                rem = n - i
                if rem < len(lit):
                    if lit.startswith(text[i:]):
                        if len(stack) == 1:
                            partial_val = text[i:]
                            partial_val_kind = root_val_kind
                        return _ret("partial", "VAL")
                    return _ret("invalid", "NONE")
                if text[i : i + len(lit)] != lit:
                    return _ret("invalid", "NONE")
                i += len(lit)
                expect_val = False
                stack[-1] = "OBJ_COMMA" if top == "OBJ_VAL" else "ARR_COMMA"
                if len(stack) == 1:
                    if active_key is not None:
                        root_vals[active_key] = {"t": True, "f": False, "n": None}[ch]
                    active_key = None
                    root_val_kind = None
            elif ch == "-" or ch in _DIGITS:
                if len(stack) == 1:
                    root_val_kind = "number"
                start_i = i
                end_i, st = _parse_number(text, i, n)
                if st == "partial":
                    if len(stack) == 1:
                        partial_val = text[i:]
                        partial_val_kind = "number"
                    return _ret("partial", "VAL")
                if st != "ok":
                    return _ret("invalid", "NONE")
                i = end_i
                expect_val = False
                stack[-1] = "OBJ_COMMA" if top == "OBJ_VAL" else "ARR_COMMA"
                if len(stack) == 1:
                    if active_key is not None:
                        root_vals[active_key] = json.loads(text[start_i:end_i])
                    active_key = None
                    root_val_kind = None
            else:
                return _ret("invalid", "NONE")
            continue

        ch = text[i]
        if top in ("OBJ_START", "OBJ_KEY"):
            if top == "OBJ_START" and ch == "}":
                stack.pop()
                i += 1
                if stack:
                    parent = stack[-1]
                    stack[-1] = "OBJ_COMMA" if parent == "OBJ_VAL" else "ARR_COMMA"
                    if len(stack) == 1:
                        active_key = None
                        root_val_kind = None
            elif ch == '"':
                end_i, key_name, st = _parse_string(text, i, n)
                if st == "partial":
                    if len(stack) == 1:
                        partial_key = key_name
                    return _ret("partial", "KEY")
                if st != "ok":
                    return _ret("invalid", "NONE")
                if len(stack) == 1:
                    root_keys.append(key_name)
                    active_key = key_name
                    root_val_kind = None
                stack[-1] = "OBJ_COLON"
                i = end_i
            else:
                return _ret("invalid", "NONE")
        elif top == "OBJ_COLON":
            if ch != ":":
                return _ret("invalid", "NONE")
            stack[-1] = "OBJ_VAL"
            expect_val = True
            i += 1
        elif top == "OBJ_COMMA":
            if ch == ",":
                stack[-1] = "OBJ_KEY"
                i += 1
            elif ch == "}":
                stack.pop()
                i += 1
                if stack:
                    parent = stack[-1]
                    stack[-1] = "OBJ_COMMA" if parent == "OBJ_VAL" else "ARR_COMMA"
                    if len(stack) == 1:
                        active_key = None
                        root_val_kind = None
            else:
                return _ret("invalid", "NONE")
        elif top == "ARR_START":
            if ch == "]":
                stack.pop()
                i += 1
                if stack:
                    parent = stack[-1]
                    stack[-1] = "OBJ_COMMA" if parent == "OBJ_VAL" else "ARR_COMMA"
                    if len(stack) == 1:
                        active_key = None
                        root_val_kind = None
            else:
                stack[-1] = "ARR_VAL"
                expect_val = True
        elif top == "ARR_COMMA":
            if ch == ",":
                stack[-1] = "ARR_VAL"
                expect_val = True
                i += 1
            elif ch == "]":
                stack.pop()
                i += 1
                if stack:
                    parent = stack[-1]
                    stack[-1] = "OBJ_COMMA" if parent == "OBJ_VAL" else "ARR_COMMA"
                    if len(stack) == 1:
                        active_key = None
                        root_val_kind = None
            else:
                return _ret("invalid", "NONE")

    if not stack:
        return _ret("complete", "EOF")
    return _ret("partial", "VAL" if expect_val else stack[-1])


def validate_json_against_schema(value, schema):
    """Validate a decoded Python JSON value against common JSON Schema keywords."""
    if not isinstance(schema, dict) or not schema:
        return True
    if "const" in schema and value != schema["const"]:
        return False
    if "enum" in schema and value not in schema["enum"]:
        return False

    t = schema.get("type")
    if t is not None:
        if t == "object" and not isinstance(value, dict):
            return False
        if t == "array" and not isinstance(value, list):
            return False
        if t == "string" and not isinstance(value, str):
            return False
        if t == "integer" and (type(value) is not int):
            return False
        if t == "number" and (isinstance(value, bool) or not isinstance(value, (int, float))):
            return False
        if t == "boolean" and not isinstance(value, bool):
            return False
        if t == "null" and value is not None:
            return False

    if isinstance(value, dict):
        props = schema.get("properties") or {}
        req = schema.get("required") or []
        for rk in req:
            if rk not in value:
                return False
        addl = schema.get("additionalProperties", True)
        for k, v in value.items():
            if k in props:
                if not validate_json_against_schema(v, props[k]):
                    return False
            elif addl is False:
                return False
            elif isinstance(addl, dict) and not validate_json_against_schema(v, addl):
                return False

    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for item in value:
            if not validate_json_against_schema(item, schema["items"]):
                return False

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            return False
        if "maximum" in schema and value > schema["maximum"]:
            return False

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            return False
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            return False

    return True


def _decode_vocab(decode_token, vocab_size):
    key = (id(decode_token), vocab_size)
    if key in _VOCAB_CACHE:
        return _VOCAB_CACHE[key]
    pieces = [decode_token(tid) for tid in range(vocab_size)]
    if len(_VOCAB_CACHE) > 8:
        _VOCAB_CACHE.clear()
    _VOCAB_CACHE[key] = pieces
    return pieces


def _quick_first_char_filter(expect):
    if expect == "ROOT":
        return frozenset("{")
    if expect == "OBJ_START":
        return frozenset('"}')
    if expect == "OBJ_KEY":
        return frozenset('"')
    if expect == "OBJ_COLON":
        return frozenset(":")
    if expect == "OBJ_COMMA":
        return frozenset(",}")
    if expect == "ARR_COMMA":
        return frozenset(",]")
    if expect == "VAL":
        return frozenset('{["tfn-0123456789')
    return None


class JsonConstraint:
    """Incremental JSON object / JSON-Schema constraint for deterministic masked sampling."""

    def __init__(self, schema=None, *, eos_token_id=None):
        self.schema = schema
        self.eos_token_id = eos_token_id
        self.spec = {"type": "json_schema" if schema is not None else "json_object", "schema": schema}
        self.constraint_sha256 = hashlib.sha256(_canonical_spec_bytes(self.spec)).hexdigest()
        self.buffer = ""

    def reset(self):
        self.buffer = ""

    def advance(self, token_text):
        self.buffer += token_text

    def is_complete(self):
        info = json_prefix_info(self.buffer)
        if info["status"] != "complete":
            return False
        if self.schema is None:
            return True
        try:
            return validate_json_against_schema(json.loads(self.buffer), self.schema)
        except json.JSONDecodeError:
            return False

    def _prefix_schema_ok(self, cand, info):
        if self.schema is None:
            return True
        props = self.schema.get("properties") or {}
        if self.schema.get("additionalProperties") is False and props:
            if len(info["root_keys"]) != len(set(info["root_keys"])):
                return False
            if any(k not in props for k in info["root_keys"]):
                return False
            if info["expect"] == "KEY" and info["partial_key"] is not None:
                pk = info["partial_key"]
                used = set(info["root_keys"])
                rem_keys = [k for k in props if k not in used]
                if not any(k.startswith(pk) for k in rem_keys):
                    return False
                # Reject incomplete backslash escapes unless a valid remaining key contains backslash.
                if cand.endswith("\\") or "\\u" in cand.rsplit('"', 1)[-1]:
                    if not any("\\" in json.dumps(k)[1:-1] for k in rem_keys):
                        return False
            if info["expect"] == "OBJ_KEY" and all(k in info["root_keys"] for k in props):
                return False

        ak = info.get("active_key")
        vk = info.get("val_kind")
        if ak is not None and ak in props and vk is not None:
            ps = props[ak]
            pt = ps.get("type")
            pv = info["partial_val"] or ""
            if pt == "integer":
                if vk != "number" or "." in pv or "e" in pv or "E" in pv:
                    return False
            elif pt == "number":
                if vk != "number":
                    return False
            elif pt == "boolean":
                if vk != "boolean":
                    return False
            elif pt == "string":
                if vk != "string":
                    return False
                if info["partial_val_kind"] == "string":
                    enums = [str(ev) for ev in ps["enum"]] if "enum" in ps else (
                        [str(ps["const"])] if "const" in ps else None
                    )
                    if enums is not None:
                        if not any(ev.startswith(pv) for ev in enums):
                            return False
                        tail = cand.rsplit('"', 1)[-1]
                        if (cand.endswith("\\") or "\\u" in tail) and not any(
                            "\\" in json.dumps(ev)[1:-1] for ev in enums
                        ):
                            return False
            elif pt == "object":
                if vk != "object":
                    return False
            elif pt == "array":
                if vk != "array":
                    return False

        for rk, rv in info["root_vals"].items():
            if rk in props and not validate_json_against_schema(rv, props[rk]):
                return False

        if info["status"] == "complete":
            try:
                return validate_json_against_schema(json.loads(cand), self.schema)
            except json.JSONDecodeError:
                return False
        return True

    def allowed_token_ids(self, decode_token, vocab_size, eos_id=None):
        eos = self.eos_token_id if eos_id is None else eos_id
        cur_info = json_prefix_info(self.buffer)
        if cur_info["status"] == "complete":
            if self._prefix_schema_ok(self.buffer, cur_info) and eos is not None and 0 <= eos < vocab_size:
                return [int(eos)]
            # Only trailing whitespace allowed if EOS cannot terminate yet
            pieces = _decode_vocab(decode_token, vocab_size)
            return [tid for tid, pc in enumerate(pieces) if pc and set(pc).issubset(_WS)]

        allowed_first = (
            None if cur_info.get("partial_val") is not None else _quick_first_char_filter(cur_info["expect"])
        )
        pieces = _decode_vocab(decode_token, vocab_size)
        prev_ws = (not self.buffer) or (self.buffer[-1] in _WS)
        out = []
        for tid, piece in enumerate(pieces):
            if tid == eos or not piece or "\ufffd" in piece:
                continue
            if prev_ws and set(piece).issubset(_WS):
                continue
            if allowed_first is not None:
                stripped = piece.lstrip(" \t\r\n")
                if stripped and stripped[0] not in allowed_first:
                    continue
            cand = self.buffer + piece
            info = json_prefix_info(cand)
            if info["status"] == "invalid":
                continue
            if not self._prefix_schema_ok(cand, info):
                continue
            out.append(tid)

        if not out and eos is not None and cur_info["status"] == "complete":
            return [int(eos)]
        return out


class ToolCallConstraint(JsonConstraint):
    """Deterministic OpenAI function/tool-call constraint outputting {name, arguments} JSON."""

    def __init__(self, tools, tool_choice="required", *, eos_token_id=None):
        names = []
        for t in tools:
            fn = t.get("function") if isinstance(t, dict) else None
            if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"]:
                names.append(fn["name"])
        if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
            forced = tool_choice.get("function", {}).get("name")
            if forced:
                names = [n for n in names if n == forced]
        if not names:
            raise ValueError("tools must define at least one callable function matching tool_choice")
        schema = {
            "type": "object",
            "properties": {
                "name": {"type": "string", "enum": names},
                "arguments": {"type": "object"},
            },
            "required": ["name", "arguments"],
            "additionalProperties": False,
        }
        super().__init__(schema=schema, eos_token_id=eos_token_id)
        self.tools = tools
        self.spec = {"type": "tool_calls", "schema": schema}
        self.constraint_sha256 = hashlib.sha256(_canonical_spec_bytes(self.spec)).hexdigest()


def format_tools_system_prompt(tools, tool_choice="required"):
    """Build deterministic system instruction describing available tools."""
    lines = ["Respond with a single JSON object matching {\"name\": <tool_name>, \"arguments\": <object>}."]
    for t in tools:
        fn = t.get("function") or {}
        p_str = json.dumps(fn.get("parameters", {}), sort_keys=True)
        lines.append(f"- {fn.get('name')}: {fn.get('description', '')} schema={p_str}")
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        lines.append(f"Required function: {tool_choice.get('function', {}).get('name')}")
    return "\n".join(lines)


def parse_tool_call(text, *, call_id="call_bitexact_0"):
    """Parse constrained JSON text into an OpenAI-compatible tool_calls entry (returns None if invalid)."""
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not isinstance(obj.get("arguments"), dict):
        return None
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": obj["name"],
            "arguments": json.dumps(obj["arguments"], sort_keys=True, ensure_ascii=False),
        },
    }


def build_constraint_mask(allowed_ids, vocab_size, device):
    """Build a [1, vocab_size] bool mask tensor from allowed token IDs (lazy torch import)."""
    import torch

    mask = torch.zeros((1, vocab_size), dtype=torch.bool, device=device)
    if allowed_ids:
        mask[0, torch.tensor(allowed_ids, dtype=torch.long, device=device)] = True
    return mask
