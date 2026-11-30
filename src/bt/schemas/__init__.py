"""JSON schemas shipped with the package, and one validator for all of them."""
import json, os
import jsonschema

DIR = os.path.dirname(os.path.abspath(__file__))


def validate(obj: dict, kind: str | None = None) -> None:
    """Raise ValueError listing every schema violation. kind defaults to the object's own 'schema' prefix."""
    kind = kind or str(obj.get("schema", "")).split("/")[0]
    p = os.path.join(DIR, f"{kind}.schema.json")
    if not os.path.exists(p):
        raise ValueError(f"unknown schema {obj.get('schema')!r}")
    errs = sorted(jsonschema.Draft202012Validator(json.load(open(p))).iter_errors(obj), key=lambda e: list(e.path))
    if errs:
        raise ValueError("; ".join(f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in errs))
