"""Deterministic partial comparisons for YAML case expectations."""


def mismatches(actual, expected, path):
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return [f"{path}: expected a mapping, got {actual!r}"]
        return [
            err for k, v in expected.items()
            for err in ([f"{path}.{k}: missing field"] if k not in actual else mismatches(actual[k], v, f"{path}.{k}"))
        ]
    if isinstance(expected, list):
        if not isinstance(actual, list):
            return [f"{path}: expected a list, got {actual!r}"]
        if expected and all(isinstance(i, dict) and "ref" in i for i in expected):
            errs = []
            for item in expected:
                ref = item["ref"]
                matches = [v for v in actual if isinstance(v, dict) and v.get("ref") == ref]
                errs += [f"{path}[ref={ref}]: expected one matching item, got {len(matches)}"] if len(matches) != 1 else mismatches(matches[0], item, f"{path}[ref={ref}]")
            return errs
        errs = [f"{path}: expected {len(expected)} items, got {len(actual)}"] if len(actual) != len(expected) else []
        for i, (v, w) in enumerate(zip(actual, expected)):
            errs.extend(mismatches(v, w, f"{path}[{i}]"))
        return errs
    if actual != expected or isinstance(actual, bool) != isinstance(expected, bool):
        return [f"{path}: expected {expected!r}, got {actual!r}"]
    return []
