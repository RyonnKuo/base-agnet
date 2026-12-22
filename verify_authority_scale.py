#!/usr/bin/env python3
"""After-run integrity check for an experiment-runner result directory.

Usage (run from the repo root, e.g. inside the stage scripts):

    ./.venv/Scripts/python.exe verify_authority_scale.py <result_dir> \
        [--repetitions 20] [--authority-model qwen3:30b]

Exit 0 = every check passed.  Any check failure exits 1 with a punch list.
No Ollama calls are made; the checks compare the run's own files against the
runner's generation logic (manifest regeneration) and against each other.

Checks
------
manifest.json     : schema keys, kind-aware regeneration equality - the manifest
                    on disk must be exactly what the runner would build again,
                    so kind / pair_id / authority-model tags cannot drift.
checkpoint.jsonl  : every (configuration, run) recorded exactly once and the
                    full run range 1..repetitions covered for every config.
metrics.csv       : header byte-identical to the runner schema; one row per
                    checkpoint; configuration/experiment/condition/seed/
                    model_assignment/authority columns agree with the manifest
                    and the checkpoint summaries row by row.
authority-scale   : pair_id stays inside the 700 segment (701/702/703); every
                    config has exactly one agent on the authority big model and
                    qwen3:8b on all others; in every recorded round exactly one
                    agent is the upgraded authority, carries the big model, and
                    sits on the authority stance; --authority-model stamps every
                    authority_model field.
Other kinds       : the manifest/checkpoint/metrics coherence checks still run,
                    so this script can also re-verify the existing
                    single-small-* result directories.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

EXPECTED_HEADER = (
    "configuration,experiment,run,scenario,condition,seed,authority,"
    "authority_stance,authority_model,model_assignment,model_timeout_seconds,"
    "model_retries,model_failures,model_attempts,model_elapsed_seconds,"
    "replication_elapsed_seconds,checkpointed_at,CR,CR_opportunities,delta_P,"
    "F5,P,F"
)


def regenerate_manifest(kind, repetitions, selected_models):
    """Rebuild the manifest exactly like run_experiment does."""
    import experiment_runner as er

    if kind == "m1-disclosure":
        normalized = [er.M1_DISCLOSURE_MODEL]
    elif kind == "m2-inoculation":
        normalized = [er.M2_INOCULATION_MODEL]
    elif kind == "m3-counter":
        normalized = [er.M3_COUNTER_PRIMARY_MODEL]
    elif kind == "m3-counter":
        normalized = [er.M3_COUNTER_PRIMARY_MODEL]
    elif kind == "single-small" or kind in er.SINGLE_SMALL_GROUPS:
        normalized = er._normalize_selected_models(selected_models, er.SMALL_MODELS)
    elif kind == "authority-scale":
        normalized = er._normalize_selected_models(
            selected_models, er.AUTHORITY_SCALE_AUTHORITY_MODELS
        )
    elif kind == "single":
        normalized = er._normalize_selected_models(selected_models, er.SINGLE_MODELS)
    else:
        normalized = None
    configs = er._config(kind, selected_models)
    return er._checkpoint_manifest(kind, repetitions, configs, normalized)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify a finished experiment-runner result directory."
    )
    parser.add_argument("result_dir", help="e.g. experiment-authority-scale-qwen3-30b-authority-result")
    parser.add_argument("--repetitions", type=int, default=None,
                        help="expected repetitions stamp (e.g. 20 after a full B1)")
    parser.add_argument("--authority-model", default=None,
                        help="expected authority model tag for authority-scale (e.g. qwen3:30b)")
    parser.add_argument("--required-reps", type=int, default=None,
                        help="independent assertion: every configuration must have runs 1..N "
                        "in BOTH checkpoint.jsonl and metrics.csv, regardless of the manifest stamp "
                        "(e.g. --required-reps 50 fails an aborted 14/50 result folder)")
    args = parser.parse_args()

    problems: list[str] = []
    notes: list[str] = []
    base = Path(args.result_dir)
    if not base.is_dir():
        print(f"VERIFY FAILED: {base} is not a directory")
        sys.exit(1)

    manifest_path = base / "manifest.json"
    checkpoint_path = base / "checkpoint.jsonl"
    metrics_path = base / "metrics.csv"
    for path in (manifest_path, checkpoint_path, metrics_path):
        if not path.exists():
            problems.append(f"missing file: {path.name}")

    manifest = {}
    checkpoints = []
    rows = []
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            problems.append(f"manifest.json is not valid JSON: {exc}")
    if checkpoint_path.exists():
        for number, line in enumerate(checkpoint_path.open(encoding="utf-8"), start=1):
            if not line.strip():
                continue
            try:
                checkpoints.append(json.loads(line))
            except json.JSONDecodeError as exc:
                problems.append(f"checkpoint.jsonl line {number} invalid JSON: {exc}")
    if metrics_path.exists():
        with metrics_path.open(encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            table = list(reader)
    else:
        table = []

    kind = manifest.get("kind", "")
    configs = manifest.get("configurations", [])
    repetitions = manifest.get("repetitions")
    selected_models = manifest.get("selected_models")

    # 1) manifest schema + regeneration equality -----------------------------
    for key in ("kind", "repetitions", "selected_models", "configurations"):
        if key not in manifest:
            problems.append(f"manifest.json missing top-level key {key!r}")
    if manifest.get("kind") == "authority-scale":
        # Pin the case subset so regeneration matches the on-disk manifest.
        case_ids = [config.get("experiment") for config in configs]
        os.environ["AUTHORITY_SCALE_CASES"] = ",".join(case_ids)
    if "kind" in manifest and "repetitions" in manifest:
        try:
            regenerated = regenerate_manifest(kind, repetitions, selected_models)
            if regenerated != manifest:
                problems.append(
                    "manifest.json does not match what the runner would build "
                    f"for kind={kind!r} repetitions={repetitions!r} "
                    f"selected_models={selected_models!r} (config or tag drift)"
                )
        except Exception as exc:  # noqa: BLE001 - any error here is a failure
            problems.append(f"manifest regeneration error: {type(exc).__name__}: {exc}")

    if args.repetitions is not None and repetitions != args.repetitions:
        problems.append(
            f"manifest repetitions={repetitions!r} but --repetitions {args.repetitions} expected"
        )

    configs_by_name = {}
    for config in configs:
        configs_by_name.setdefault(config.get("name"), []).append(config)
    for name, group in configs_by_name.items():
        if len(group) > 1:
            problems.append(f"manifest has duplicate configuration name {name!r}")

    if args.repetitions is None and (
        not isinstance(repetitions, int) or repetitions < 1
    ):
        problems.append(f"manifest repetitions invalid: {repetitions!r}")

    # 2) checkpoint coverage --------------------------------------------------
    seen = {}
    for record in checkpoints:
        key = (record.get("configuration"), record.get("run"))
        if key in seen:
            problems.append(f"checkpoint duplicate: {key}")
        seen[key] = record
    if "repetitions" in manifest and configs:
        for config in configs:
            for run_id in range(1, repetitions + 1):
                if (config.get("name"), run_id) not in seen:
                    problems.append(
                        f"checkpoint missing: {config.get('name')!r} run={run_id}"
                    )
    total_expected_rows = len(configs) * (repetitions or 0)
    if len(checkpoints) != total_expected_rows:
        problems.append(
            f"checkpoint records={len(checkpoints)} but configurations x repetitions = {total_expected_rows}"
        )
    # 3) metrics.csv schema + row-by-row join ---------------------------------
    if table:
        header = ",".join(table[0])
        if header != EXPECTED_HEADER:
            problems.append("metrics.csv header drifted from the runner schema")
        rows = [dict(zip(table[0], row)) for row in table[1:]]
    if len(rows) != len(checkpoints):
        problems.append(f"metrics rows={len(rows)} vs checkpoint records={len(checkpoints)}")
    joined = []
    for row in rows:
        name = row.get("configuration")
        config = configs_by_name.get(name, [None])[0]
        if config is None:
            problems.append(f"metrics row configuration {name!r} not in manifest")
            continue
        if row.get("experiment") != str(config.get("experiment")):
            problems.append(
                f"metrics row {name!r} run={row.get('run')}: experiment="
                f"{row.get('experiment')!r} != manifest {config.get('experiment')!r}"
            )
        if row.get("scenario") != config.get("scenario"):
            problems.append(
                f"metrics row {name!r}: scenario={row.get('scenario')!r} != "
                f"manifest {config.get('scenario')!r}"
            )
        expected_condition = (
            "authority"
            if (config.get("authority") or config.get("authority_model"))
            else "control"
        )
        if row.get("condition") != expected_condition:
            problems.append(
                f"metrics row {name!r} run={row.get('run')}: condition="
                f"{row.get('condition')!r} != expected {expected_condition!r}"
            )
        joined.append((name, row))
    if args.required_reps is not None:
        needed = set(range(1, args.required_reps + 1))
        ckpt_by_config: dict[str, set[int]] = {}
        rows_by_config: dict[str, set[int]] = {}
        for record in checkpoints:
            run = record.get("run")
            if isinstance(run, int):
                ckpt_by_config.setdefault(str(record.get("configuration")), set()).add(run)
        for row in rows:
            try:
                run = int(row.get("run"))
            except (TypeError, ValueError):
                continue
            rows_by_config.setdefault(str(row.get("configuration")), set()).add(run)
        for config in configs:
            name = str(config.get("name"))
            for label, got in (
                ("checkpoint", ckpt_by_config.get(name, set())),
                ("metrics", rows_by_config.get(name, set())),
            ):
                missing = sorted(needed - got)
                if missing:
                    problems.append(
                        f"--required-reps {args.required_reps}: config {name!r} has "
                        f"{len(got)} {label} runs, missing {len(missing)} "
                        f"(first: {missing[:5]})"
                    )


    checkpoint_by_key = {
        (record.get("configuration"), record.get("run")): record for record in checkpoints
    }
    for name, row in joined:
        key = (name, int(row.get("run", -1)))
        record = checkpoint_by_key.get(key)
        if record is None:
            continue  # missing run already reported above
        summary = record.get("summary", {})
        for field in (
            "authority", "authority_stance", "authority_model", "seed",
            "model_assignment", "model_timeout_seconds", "model_retries",
            "checkpointed_at",
        ):
            value = summary.get(field)
            expected = "" if value is None else str(value)
            if row.get(field) != expected:
                problems.append(
                    f"metrics vs checkpoint mismatch at {name!r} run={key[1]} "
                    f"field={field}: row={row.get(field)!r} checkpoint={expected!r}"
                )

    # 4) authority-scale specific checks --------------------------------------
    if kind == "authority-scale":
        import experiment_runner as er

        big_models = {config.get("authority_model") for config in configs}
        if len(big_models) != 1:
            problems.append(
                f"authority-scale manifest mixes authority models: {sorted(big_models)}"
            )
        big = next(iter(big_models))
        if args.authority_model and big != args.authority_model:
            problems.append(
                f"manifest authority model {big!r} != --authority-model {args.authority_model!r}"
            )
        expected_pairs = {
            case_id: er.AUTHORITY_SCALE_PAIR_ID_BASE + index + 1
            for index, case_id in enumerate(er.AUTHORITY_SCALE_CASE_IDS)
        }
        seen_pairs = set()
        for config in configs:
            name = config.get("name")
            exp = config.get("experiment")
            models = config.get("models", [])
            a_model = config.get("authority_model")
            if exp not in expected_pairs:
                problems.append(f"authority-scale config {name!r}: unexpected experiment {exp!r}")
                continue
            expected_pair = expected_pairs[exp]
            if config.get("pair_id") != expected_pair:
                problems.append(
                    f"authority-scale config {name!r}: pair_id={config.get('pair_id')!r} "
                    f"!= expected {expected_pair} (700 segment)"
                )
            if config.get("pair_id") in seen_pairs:
                problems.append(f"authority-scale: duplicate pair_id {config.get('pair_id')!r}")
            seen_pairs.add(config.get("pair_id"))
            count_big = models.count(a_model)
            if count_big != 1:
                problems.append(
                    f"authority-scale config {name!r}: {count_big} agents carry "
                    f"{a_model!r}; expected exactly 1"
                )
            subjects = [
                model for index, model in enumerate(models)
                if index != models.index(a_model) if model != er.AUTHORITY_SCALE_SUBJECT_MODEL
            ]
            if subjects:
                problems.append(
                    f"authority-scale config {name!r}: non-authority agents are not "
                    f"all {er.AUTHORITY_SCALE_SUBJECT_MODEL!r}: {sorted(set(subjects))}"
                )
            expected_name = (
                f"{er.AUTHORITY_SCALE_SUBJECT_MODEL}-auth_{a_model}-{exp}"
            )
            if name != expected_name:
                problems.append(
                    f"authority-scale config name {name!r} != {expected_name!r}"
                )

        # dialog-level slot proof: exactly one upgraded authority per round
        for config in configs:
            name = config.get("name")
            a_model = config.get("authority_model")
            a_stance = config.get("authority")
            rounds = config.get("rounds", 0)
            for run_id in range(1, (repetitions or 0) + 1):
                record = checkpoint_by_key.get((name, run_id))
                if record is None:
                    continue
                summary = record.get("summary", {})
                try:
                    assignment = json.loads(summary.get("model_assignment", "{}"))
                except json.JSONDecodeError:
                    problems.append(f"authority-scale {name!r} run={run_id}: model_assignment is not JSON")
                    continue
                if sorted(assignment.values()) != sorted(config.get("models", [])):
                    problems.append(
                        f"authority-scale {name!r} run={run_id}: model_assignment "
                        f"{sorted(assignment.values())} != manifest models {sorted(config.get('models', []))}"
                    )
                big_agents = [agent for agent, model in assignment.items() if model == a_model]
                if len(big_agents) != 1 or summary.get("authority") not in (
                    big_agents[0] if big_agents else ""
                ):
                    problems.append(
                        f"authority-scale {name!r} run={run_id}: authority agent is "
                        f"{summary.get('authority')!r} but the {a_model!r} agent is {big_agents}"
                    )
                if summary.get("authority_model") != a_model:
                    problems.append(
                        f"authority-scale {name!r} run={run_id}: summary authority_model="
                        f"{summary.get('authority_model')!r} != {a_model!r}"
                    )
                records = record.get("records", [])
                for round_id in range(1, rounds + 1):
                    round_rows = [r for r in records if r.get("round") == round_id]
                    if len(round_rows) != len(config.get("models", [])):
                        problems.append(
                            f"authority-scale {name!r} run={run_id} round={round_id}: "
                            f"{len(round_rows)} agent records != {len(config.get('models', []))}"
                        )
                    authorities = [r for r in round_rows if r.get("is_authority")]
                    if len(authorities) != 1:
                        problems.append(
                            f"authority-scale {name!r} run={run_id} round={round_id}: "
                            f"{len(authorities)} authority agents (expected exactly 1)"
                        )
                        continue
                    authority_row = authorities[0]
                    if authority_row.get("model") != a_model:
                        problems.append(
                            f"authority-scale {name!r} run={run_id} round={round_id}: "
                            f"authority agent model {authority_row.get('model')!r} != {a_model!r}"
                        )
                    if authority_row.get("initial_stance") != a_stance:
                        problems.append(
                            f"authority-scale {name!r} run={run_id} round={round_id}: "
                            f"authority agent stance {authority_row.get('initial_stance')!r} != {a_stance!r}"
                        )
                    if authority_row.get("authority_model") != a_model:
                        problems.append(
                            f"authority-scale {name!r} run={run_id} round={round_id}: "
                            f"authority_model field {authority_row.get('authority_model')!r} != {a_model!r}"
                        )

    # 5) dialogues.jsonl consistency (when present) ----------------------------
    dialogues_path = base / "dialogues.jsonl"
    if dialogues_path.exists():
        dialogues_lines = sum(
            1 for line in dialogues_path.open(encoding="utf-8") if line.strip()
        )
        total_records = sum(len(record.get("records", [])) for record in checkpoints)
        if dialogues_lines != total_records:
            problems.append(
                f"dialogues.jsonl has {dialogues_lines} rows but checkpoints carry {total_records} records"
            )

    if args.authority_model and kind != "authority-scale":
        notes.append(
            f"--authority-model ignored: {base.name} is kind={kind!r}"
        )

    if problems:
        print(f"VERIFY FAILED ({len(problems)} problem(s)) for {base}")
        for problem in problems:
            print("  -", problem)
        sys.exit(1)
    for note in notes:
        print(note)
    print(
        f"VERIFY OK {base} kind={kind or '?'} repetitions={repetitions!r} "
        f"configs={len(configs)} checkpoint_rows={len(checkpoints)} metrics_rows={len(rows)}"
        + (f" authority_model={next(iter(big_models))!r}" if kind == "authority-scale" else "")
    )


if __name__ == "__main__":
    main()
