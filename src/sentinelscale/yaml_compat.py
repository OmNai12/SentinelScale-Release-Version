"""YAML serialization and parsing layer with PyYAML primary support and zero-dep fallback.

Ensures SentinelScale's strict YAML Action Plan validation and config loading run
both with PyYAML installed in production and in bare Python test environments.
"""

from __future__ import annotations

from typing import Any

try:
    import yaml as _pyyaml  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - exercised when PyYAML is not yet installed
    _pyyaml = None


class YAMLError(ValueError):
    """Raised when a YAML payload is syntactically malformed."""


def _parse_scalar(token: str) -> Any:
    token = token.strip()
    if token == "" or token in ("null", "~", "None"):
        return None
    if token in ("true", "True"):
        return True
    if token in ("false", "False"):
        return False
    if (token.startswith('"') and token.endswith('"')) or (
        token.startswith("'") and token.endswith("'")
    ):
        if len(token) < 2:
            raise YAMLError(f"Unterminated string literal: {token}")
        return token[1:-1]
    if token.startswith("{") and token.endswith("}"):
        return _parse_inline_map(token[1:-1])
    if token.startswith("[") and token.endswith("]"):
        inner = token[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in _split_top_level(inner, ",")]
    # Reject unclosed braces/brackets
    if any(ch in token for ch in ("{", "}", "[", "]")):
        raise YAMLError(f"Malformed inline YAML collection: {token}")
    try:
        if "." not in token and "e" not in token.lower():
            return int(token)
        return float(token)
    except ValueError:
        return token


def _split_top_level(text: str, sep: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_quote: str | None = None
    for ch in text:
        if in_quote:
            buf.append(ch)
            if ch == in_quote:
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
            buf.append(ch)
        elif ch in ("{", "["):
            depth += 1
            buf.append(ch)
        elif ch in ("}", "]"):
            depth -= 1
            if depth < 0:
                raise YAMLError(f"Unbalanced brackets in: {text}")
            buf.append(ch)
        elif ch == sep and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if in_quote is not None or depth != 0:
        raise YAMLError(f"Unclosed quote or bracket in: {text}")
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_inline_map(inner: str) -> dict[str, Any]:
    inner = inner.strip()
    if not inner:
        return {}
    result: dict[str, Any] = {}
    for entry in _split_top_level(inner, ","):
        if ":" not in entry:
            raise YAMLError(f"Expected key: value in inline mapping, got '{entry}'")
        k, v = entry.split(":", 1)
        key = k.strip().strip('"').strip("'")
        if not key:
            raise YAMLError(f"Empty key in inline mapping: '{entry}'")
        result[key] = _parse_scalar(v)
    return result


def _strip_comment(line: str) -> str:
    in_quote: str | None = None
    for idx, ch in enumerate(line):
        if in_quote:
            if ch == in_quote:
                in_quote = None
        elif ch in ('"', "'"):
            in_quote = ch
        elif ch == "#" and (idx == 0 or line[idx - 1].isspace()):
            return line[:idx].rstrip()
    if in_quote is not None:
        raise YAMLError(f"Unterminated quote in line: {line}")
    return line.rstrip()


def _fallback_safe_load(text: str) -> Any:
    if not isinstance(text, str):
        raise YAMLError("YAML input must be a string")

    cleaned: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        if "\t" in raw_line[: len(raw_line) - len(raw_line.lstrip())]:
            raise YAMLError("Tabs are not permitted for YAML indentation")
        stripped_comment = _strip_comment(raw_line)
        if not stripped_comment.strip() or stripped_comment.strip() == "---":
            continue
        indent = len(stripped_comment) - len(stripped_comment.lstrip(" "))
        cleaned.append((indent, stripped_comment.strip()))

    if not cleaned:
        return None

    def parse_block(index: int, expected_indent: int) -> tuple[Any, int]:
        if cleaned[index][1].startswith("- ") or cleaned[index][1] == "-":
            items: list[Any] = []
            while index < len(cleaned):
                indent, content = cleaned[index]
                if indent < expected_indent:
                    break
                if indent != expected_indent or not (content.startswith("- ") or content == "-"):
                    raise YAMLError(f"Unexpected list indentation or syntax at: {content}")
                rest = content[1:].strip()
                index += 1
                if not rest:
                    if index < len(cleaned) and cleaned[index][0] > expected_indent:
                        sub, index = parse_block(index, cleaned[index][0])
                        items.append(sub)
                    else:
                        items.append(None)
                else:
                    items.append(_parse_scalar(rest))
            return items, index

        mapping: dict[str, Any] = {}
        while index < len(cleaned):
            indent, content = cleaned[index]
            if indent < expected_indent:
                break
            if indent > expected_indent:
                raise YAMLError(f"Unexpected indentation at: {content}")
            if ":" not in content:
                raise YAMLError(f"Missing ':' in YAML mapping line: {content}")
            key_part, val_part = content.split(":", 1)
            key = key_part.strip().strip('"').strip("'")
            if not key:
                raise YAMLError(f"Empty YAML key in line: {content}")
            val_str = val_part.strip()
            index += 1
            if val_str == "":
                if index < len(cleaned) and cleaned[index][0] > expected_indent:
                    sub, index = parse_block(index, cleaned[index][0])
                    mapping[key] = sub
                else:
                    mapping[key] = None
            else:
                mapping[key] = _parse_scalar(val_str)
        return mapping, index

    parsed, next_idx = parse_block(0, cleaned[0][0])
    if next_idx != len(cleaned):
        raise YAMLError(f"Trailing unparsed YAML content at line {next_idx + 1}")
    return parsed


def _format_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    if (
        text == ""
        or any(ch in text for ch in (":", "#", "{", "}", "[", "]", "\n", "%", "|", ">"))
        or text.strip() != text
    ):
        escaped = text.replace('"', '\\"')
        return f'"{escaped}"'
    return text


def _fallback_safe_dump(data: Any, indent: int = 0) -> str:
    pad = " " * indent
    if isinstance(data, dict):
        lines: list[str] = []
        for key, value in data.items():
            if isinstance(value, dict) and value:
                lines.append(f"{pad}{key}:")
                lines.append(_fallback_safe_dump(value, indent + 2).rstrip("\n"))
            elif isinstance(value, list) and value:
                lines.append(f"{pad}{key}:")
                for item in value:
                    if isinstance(item, dict):
                        lines.append(f"{pad}  -")
                        lines.append(_fallback_safe_dump(item, indent + 4).rstrip("\n"))
                    else:
                        lines.append(f"{pad}  - {_format_scalar(item)}")
            elif isinstance(value, list):
                lines.append(f"{pad}{key}: []")
            elif isinstance(value, dict):
                lines.append(f"{pad}{key}: {{}}")
            else:
                lines.append(f"{pad}{key}: {_format_scalar(value)}")
        return "\n".join(lines) + "\n"
    return f"{pad}{_format_scalar(data)}\n"


def safe_load_yaml(text: str) -> Any:
    """Safely parse YAML string into Python dictionaries/lists."""
    if _pyyaml is not None:
        try:
            return _pyyaml.safe_load(text)
        except Exception as exc:  # pragma: no cover
            raise YAMLError(str(exc)) from exc
    return _fallback_safe_load(text)


def safe_dump_yaml(data: Any) -> str:
    """Serialize Python nested dicts/lists into clean auditable YAML."""
    if _pyyaml is not None:
        return str(_pyyaml.safe_dump(data, sort_keys=False, default_flow_style=False))
    return _fallback_safe_dump(data)
