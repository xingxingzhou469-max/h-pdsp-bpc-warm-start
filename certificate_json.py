"""Compact, strict JSON transport for certificates of arbitrary tree depth."""

import json
import re
from math import isfinite
from json.encoder import encode_basestring_ascii


_WHITESPACE = re.compile(r'[ \t\n\r]*')


def _invalid_constant(value):
    raise ValueError(f'invalid JSON numeric constant {value!r}')


def _finite_float(value):
    number = float(value)
    if not isfinite(number):
        raise ValueError(f'JSON number out of float range: {value!r}')
    return number


def loads(raw):
    text = raw.decode('utf-8') if isinstance(raw, bytes) else raw
    scalar = json.JSONDecoder(parse_float=_finite_float, parse_constant=_invalid_constant).raw_decode

    def space(pos):
        return _WHITESPACE.match(text, pos).end()

    def read(pos):
        start = text[pos:pos+1]
        if start not in ('{', '['):
            return scalar(text, pos)
        is_object = start == '{'
        end = '}' if is_object else ']'
        result = {} if is_object else []
        pos = space(pos+1)
        if text.startswith(end, pos):
            return result, pos+1
        while True:
            if is_object:
                if not text.startswith('"', pos):
                    raise json.JSONDecodeError('expected an object key', text, pos)
                key, pos = scalar(text, pos)
                pos = space(pos)
                if key in result:
                    raise json.JSONDecodeError(f'duplicate JSON field {key!r}', text, pos)
                if not text.startswith(':', pos):
                    raise json.JSONDecodeError('expected a colon', text, pos)
                pos = space(pos+1)
            child, pos = yield pos
            if is_object:
                result[key] = child
            else:
                result.append(child)
            pos = space(pos)
            if text.startswith(end, pos):
                return result, pos+1
            if not text.startswith(',', pos):
                raise json.JSONDecodeError(f'expected a comma or {end}', text, pos)
            pos = space(pos+1)

    # Explicitly resume the enclosing container when its next value is done.
    pending = [read(space(0))]
    completed = None
    while pending:
        try:
            pos = pending[-1].send(completed)
        except StopIteration as done:
            pending.pop()
            completed = done.value
        else:
            pending.append(read(pos))
            completed = None
    result, pos = completed
    if space(pos) != len(text):
        raise json.JSONDecodeError('extra data', text, pos)
    return result


def dumps(document):
    chunks = []
    pending = [(False, document)]
    scalar = json.JSONEncoder(allow_nan=False).encode
    while pending:
        literal, value = pending.pop()
        if literal:
            chunks.append(value)
        elif isinstance(value, dict):
            chunks.append('{')
            pending.append((True, '}'))
            for index, (key, child) in enumerate(reversed(value.items())):
                if index:
                    pending.append((True, ','))
                pending.append((False, child))
                pending.append((True, encode_basestring_ascii(key)+':'))
        elif isinstance(value, (list, tuple)):
            chunks.append('[')
            pending.append((True, ']'))
            for index, child in enumerate(reversed(value)):
                if index:
                    pending.append((True, ','))
                pending.append((False, child))
        else:
            chunks.append(scalar(value))
    return ''.join(chunks)
