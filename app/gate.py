"""Quality gate: every limit must hold. A metric that is missing counts as a failure."""


def check_gate(metrics: dict, limits: dict, judged: bool) -> tuple[bool, list[dict]]:
    checks = []
    for name, rule in limits.items():
        if rule.get("only_if_judged") and not judged:
            continue
        if "min" not in rule and "max" not in rule:
            raise ValueError(f"gate rule '{name}' needs min or max")
        value = metrics.get(name)
        ok = value is not None and value >= rule.get("min", float("-inf")) and value <= rule.get("max", float("inf"))
        checks.append({"metric": name, "value": value, "min": rule.get("min"), "max": rule.get("max"), "passed": ok})
    return bool(checks) and all(c["passed"] for c in checks), checks
