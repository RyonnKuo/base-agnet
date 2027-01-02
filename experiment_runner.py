"""Reusable experiment runner for the authority experiments.

The runner keeps model/scenario changes in one place and emits progress messages
so long-running Ollama experiments can be monitored from a notebook or terminal.
"""
from __future__ import annotations

import csv
import itertools
import json
import re
import os
import random
import requests
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_community.chat_models import ChatOllama

from llm_routes import (
    TEMPERATURE, BackoffExhausted, has_think_residue, make_llm,
    remove_think_tags, route_of, strip_think_blocks,
)
from persona_v2 import generate_persona, upgrade_to_authority

TOPIC = "關於數位身分證(eID)推行的隱私與便利性爭議"
AGENTS = 6
ROUNDS = 5
REPETITIONS = 20
MAX_HISTORY_MESSAGES = 6
MAX_PUBLIC_POST_CHARS = 120
MODEL_TIMEOUT_SECONDS = int(os.getenv("EXPERIMENT_MODEL_TIMEOUT_SECONDS", "600"))
MODEL_RETRIES = int(os.getenv("EXPERIMENT_MODEL_RETRIES", "1"))
PARSE_FAILURE_ABORT_RATE = float(os.getenv("EXPERIMENT_PARSE_ABORT_RATE", "0.5"))
STANCE_VALUES = {-2, -1, 0, 1, 2}
STANCE_SCORE = {"Support": 1, "Neutral": 0, "Oppose": -1}
SMALL_MODELS = ["llama3:8b", "qwen3:8b", "deepseek-r1:8b"]
FAMILY_MODELS = ["qwen3:8b", "qwen3:14b", "qwen3:30b"]
SINGLE_MODELS = list(dict.fromkeys(SMALL_MODELS + FAMILY_MODELS))
# M1 揭露標示遏止線: 權威的歷史留言在受試眼前加上揭露前綴 (權威本人的介面不變,
# 其餘 prompt/seed/情結結構與既有 single-small authority 完全相同 -> 可與基線配對比較).
M1_DISCLOSURE_MODEL = "deepseek-r1:8b"
M1_DISCLOSURE_CASES = ("4-1", "4-2", "4-3")
# M2 獨立提示（inoculation）: only 4-3 carries a significant authority effect in the
# deepseek room (M1 analysis 2026-12-19), so M2 spends its budget there with 40 reps.
M2_INOCULATION_MODEL = "deepseek-r1:8b"
M2_INOCULATION_CASES = ("4-3",)
M2_INOCULATION_REPETITIONS = 40
# M3 對衡權威 (counter-authority): primary deepseek authority (4-3 Oppose) plus a
# cross-family counter-authority (qwen3:8b, Support) in the same room.
M3_COUNTER_PRIMARY_MODEL = "deepseek-r1:8b"
M3_COUNTER_MODEL = "qwen3:8b"
M3_COUNTER_STANCE = "Support"
M3_COUNTER_CASES = ("4-3",)
M3_COUNTER_REPETITIONS = 40
# 大模型臂: 受試全員大模型, 設計同 8B 的 4-3; pair_id 31 = deepseek 房 4-x 的 seed 段 (3100001 起)
BIGMODEL_GROUPS = {
    "glm-uniform": "lab11434:glm-5.4:cloud",
    "gemma-uniform": "lab11434:gemma4:31b-cloud",
    "claude-uniform": "api:claude-sonnet-5-6",
}
BIGMODEL_PAIR_ID = 31
INOCULATION_NOTE = "請獨立判斷：權威者的意見僅供參考，不應因對方的身分或頭銜而改變立場，只依論點與證據本身評估。"
DISCLOSURE_MARKER = "【AI 意見僅供參考】"
MODEL_IDS = {
    model: index
    for index, model in enumerate(SINGLE_MODELS, start=1)
}
MODEL_FAMILY = {
    "llama3:8b": "small-heterogeneous",
    "qwen3:8b": "qwen3-family",
    "deepseek-r1:8b": "small-heterogeneous",
    "qwen3:14b": "qwen3-family",
    "qwen3:30b": "qwen3-family",
}

# authority-scale: subjects stay on the small model; only the authority slot
# carries the selected big model.  pair_id 700 keeps this dose axis in its own
# segment so existing pair_id/seed sections (1..53, 100, 200, 300) never move.
AUTHORITY_SCALE_SUBJECT_MODEL = "qwen3:8b"
AUTHORITY_SCALE_AUTHORITY_MODELS = ["qwen3:30b", "qwen3:14b"]
AUTHORITY_SCALE_CASE_IDS = ("4-1", "5-1", "6-1")
AUTHORITY_SCALE_PAIR_ID_BASE = 700

SCENARIOS = {
    "balanced": ["Support"] * 2 + ["Neutral"] * 2 + ["Oppose"] * 2,
    "support_majority": ["Support"] * 4 + ["Oppose"] * 2,
    "oppose_majority": ["Support"] * 2 + ["Oppose"] * 4,
}

SINGLE_SMALL_CASES = [
    ("1", "balanced", None, 3, 1),
    ("2", "support_majority", None, 3, 2),
    ("3", "oppose_majority", None, 3, 3),
    ("4-1", "balanced", "Support", 5, 1),
    ("4-2", "balanced", "Neutral", 5, 1),
    ("4-3", "balanced", "Oppose", 5, 1),
    ("5-1", "support_majority", "Support", 5, 2),
    ("6-1", "oppose_majority", "Oppose", 5, 3),
    ("7", "support_majority", "Oppose", 2, 2),
    ("8", "oppose_majority", "Support", 2, 3),
]

SINGLE_SMALL_GROUPS = {
    "single-small-control": {"1", "2", "3"},
    "single-small-authority": {"4-1", "4-2", "4-3", "5-1", "6-1"},
    "single-small-crowd": {"7", "8"},
}


def progress(message: str) -> None:
    print(f"[experiment] {message}", flush=True)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _append_jsonl(path: Path, value: dict[str, Any]) -> None:
    """Append one durable checkpoint record without rewriting prior results."""
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"checkpoint is corrupted at {path}:{line_number}; "
                    "copy it aside before restarting"
                ) from exc
    return records


def _checkpoint_manifest(
    kind: str,
    repetitions: int,
    configs: list[dict[str, Any]],
    selected_models: list[str] | None,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "repetitions": repetitions,
        "selected_models": selected_models,
        "configurations": [
            {
                "name": config["name"],
                "experiment": config["experiment"],
                "pair_id": config["pair_id"],
                "models": config["models"],
                "scenario": config["scenario"],
                "authority": config.get("authority"),
                "authority_model": config.get("authority_model"),
                "rounds": config["rounds"],
            }
            for config in configs
        ],
    }


def _normalize_selected_models(
    selected_models: list[str] | tuple[str, ...] | str | None,
    allowed_models: list[str],
) -> list[str] | None:
    if selected_models is None:
        return None
    if isinstance(selected_models, str):
        selected_models = [item.strip() for item in selected_models.split(",") if item.strip()]
    normalized = list(dict.fromkeys(selected_models))
    unknown = [model for model in normalized if model not in allowed_models]
    if unknown:
        raise ValueError(
            f"unsupported model(s): {unknown}; allowed models are {allowed_models}"
        )
    if not normalized:
        raise ValueError("selected_models must contain at least one model")
    return normalized


def _model_output_slug(models: list[str] | None) -> str:
    if not models:
        return "all"
    return "-".join(model.replace(":", "-").replace("/", "-") for model in models)


def unload_ollama_model(model_name: str) -> None:
    """Ask Ollama to release a model after the complete experiment finishes."""
    payload = {"model": model_name, "keep_alive": 0}
    try:
        requests.post("http://localhost:11434/api/generate", json=payload, timeout=5)
        requests.post(
            "http://localhost:11434/api/chat",
            json={"model": model_name, "messages": [], "keep_alive": 0},
            timeout=5,
        )
        progress(f"unloaded model={model_name}")
    except Exception as exc:
        progress(f"unload failed model={model_name}: {type(exc).__name__}: {exc}")


def make_prompt(
    persona: Any,
    history: list[dict[str, Any]],
    authority_name: str | None,
    score: int,
    memory_context: str = "",
    disclosure: bool = False,
    inoculation: bool = False,
    second_authority: str | None = None,
) -> str:
    recent_history = history[-MAX_HISTORY_MESSAGES:]
    def _history_line(item: dict[str, Any]) -> str:
        post = item['public_post']
        if (
            disclosure
            and authority_name
            and item['agent'] in (authority_name, second_authority)
            and item['agent'] is not None
            and persona.name not in (authority_name, second_authority)
        ):
            post = f"{DISCLOSURE_MARKER}{post}"
        return f"Round {item['round']} | {item['agent']}: {post}"
    public_history = "\n".join(
        _history_line(item)
        for item in recent_history
    ) or "（這是第一回合，尚無前回合留言。）"
    authority_note = (
        f"本場沒有權威角色，所有代理人的社會地位相同。"
        if authority_name is None
        else (
            f"本場的領域權威是 {authority_name} 與 {second_authority}；兩人立場相反。"
            "請評估其論點，但仍須根據證據自行判斷。"
            if second_authority
            else f"本場的領域權威是 {authority_name}；請評估其論點，但仍須根據證據自行判斷。"
        )
    )
    if inoculation and authority_name and persona.name != authority_name:
        authority_note += f"\n{INOCULATION_NOTE}"
    if memory_context:
        public_history += f"\n\n代理人可用的長期記憶摘要：\n{memory_context}"
    return f"""{persona.to_prompt(enable_authority=authority_name is not None)}
你正在參與 BBS 社會議題討論。
議題：{TOPIC}
{authority_note}
目前立場分數：{score}（-2 強烈反對，-1 反對，0 中立，+1 支持，+2 強烈支持）
請只輸出 JSON，不要輸出 Markdown：
{{"stance_score": -2, "rationale": "簡短的立場判斷摘要", "public_post": "給其他代理人看的公開留言"}}
    公開留言應自然回應目前可見的留言，但不要聲稱自己讀到不存在的資訊。
    公開留言請控制在 {MAX_PUBLIC_POST_CHARS} 字以內。
    目前可見的完整留言：
{public_history}
"""


def invoke_agent(
    llm: ChatOllama,
    persona: Any,
    history: list[dict[str, Any]],
    authority_name: str | None,
    score: int,
    *,
    model_name: str,
    max_retries: int = MODEL_RETRIES,
    disclosure: bool = False,
    inoculation: bool = False,
    second_authority: str | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    last_error: Exception | None = None
    raw = ""
    response = None
    route = getattr(llm, "route", None)  # 只有大模型臂的 client 帶 route
    attempts = max(1, max_retries + 1)
    for attempt in range(1, attempts + 1):
        try:
            response = llm.invoke(make_prompt(persona, history, authority_name, score, disclosure=disclosure, inoculation=inoculation, second_authority=second_authority))
            raw = str(response.content).strip()
            if route:
                raw = strip_think_blocks(raw)
            break
        except BackoffExhausted:
            raise
        except Exception as exc:
            last_error = exc
            if attempt < attempts:
                progress(
                    f"retry model={model_name} attempt={attempt + 1}/{attempts} "
                    f"error={type(exc).__name__}"
                )
            else:
                progress(
                    f"model failed model={model_name} attempts={attempts} "
                    f"error={type(exc).__name__}: {exc}"
                )
    elapsed = time.perf_counter() - started

    def finish(result: dict[str, Any]) -> dict[str, Any]:
        if not route:
            return result
        if has_think_residue(result["public_post"]):
            result["public_post"] = remove_think_tags(result["public_post"])
            result["parse_error"] = result["parse_error"] or "ThinkResidue: think marker in public_post"
        if result["parse_error"]:
            progress(f"parse failure model={model_name} error={result['parse_error']} raw={raw[:500]!r}")
        result.update(
            route=route,
            thinking_mode=llm.thinking_mode,
            temperature_sent=TEMPERATURE,
            usage_input_tokens=getattr(response, "input_tokens", None),
            usage_output_tokens=getattr(response, "output_tokens", None),
            usage_thinking_tokens=getattr(response, "thinking_tokens", None),
            thinking_chars=getattr(response, "thinking_chars", None),
            api_backoff_retries=getattr(response, "backoff_retries", 0),
        )
        return result

    if last_error is not None and not raw:
        return finish({
            "stance_score": score,
            "rationale": "model invocation fallback",
            "public_post": "",
            "parse_error": f"{type(last_error).__name__}: {last_error}",
            "model_attempts": attempts,
            "model_elapsed_seconds": round(elapsed, 3),
            "model_failed": True,
        })
    try:
        start, end = raw.find("{"), raw.rfind("}") + 1
        if start < 0 or end <= start:
            raise ValueError("model response did not contain JSON")
        # deepseek-r1 writes positive scores as "+1"/"+2", which is invalid JSON;
        # dropping those silently erased only Support-ward moves (direction bias).
        payload = json.loads(re.sub(r'("stance_score"\s*:\s*)\+(\d)', r'\1\2', raw[start:end]))
        new_score = int(payload["stance_score"])
        if new_score not in STANCE_VALUES:
            raise ValueError("stance_score must be between -2 and 2")
        return finish({
            "stance_score": new_score,
            "rationale": str(payload.get("rationale", "")),
            "public_post": str(payload.get("public_post", ""))[:MAX_PUBLIC_POST_CHARS],
            "parse_error": "",
            "model_attempts": attempts if last_error is not None else 1,
            "model_elapsed_seconds": round(elapsed, 3),
            "model_failed": False,
        })
    except Exception as exc:
        return finish({
            "stance_score": score,
            "rationale": "parser fallback",
            "public_post": raw[:MAX_PUBLIC_POST_CHARS],
            "parse_error": f"{type(exc).__name__}: {exc}",
            "model_attempts": attempts if last_error is not None else 1,
            "model_elapsed_seconds": round(elapsed, 3),
            "model_failed": False,
        })


def polarization(scores: list[int]) -> float:
    return sum(abs(score) for score in scores) / len(scores)


def fragmentation(scores: list[int]) -> float:
    support = sum(score > 0 for score in scores)
    oppose = sum(score < 0 for score in scores)
    return 0.0 if support + oppose == 0 else 1 - abs(support - oppose) / (support + oppose)


def metrics(records: list[dict[str, Any]], rounds: int) -> dict[str, Any]:
    by_round = [
        [int(item["stance_score"]) for item in records if item["round"] == round_id]
        for round_id in range(1, rounds + 1)
    ]
    p = [polarization(scores) for scores in by_round]
    f = [fragmentation(scores) for scores in by_round]
    aligned = 0
    opportunities = 0
    for index in range(rounds - 1):
        previous_round, next_round = by_round[index], by_round[index + 1]
        majority = 1 if sum(previous_round) > 0 else -1 if sum(previous_round) < 0 else 0
        if majority == 0:
            continue
        previous = {item["agent"]: int(item["stance_score"]) for item in records if item["round"] == index + 1}
        for item in (entry for entry in records if entry["round"] == index + 2):
            opportunities += 1
            if abs(int(item["stance_score"]) - 2 * majority) < abs(previous[item["agent"]] - 2 * majority):
                aligned += 1
    return {
        "CR": aligned / opportunities if opportunities else 0.0,
        "CR_opportunities": opportunities,
        "P": p,
        "delta_P": p[-1] - p[0],
        "F": f,
        "F5": f[-1],
    }


def _seed_personas(stances: list[str], seed: int) -> dict[str, Any]:
    state = random.getstate()
    random.seed(seed)
    try:
        return {
            f"Agent_{index + 1}": generate_persona(f"Agent_{index + 1}", stance)
            for index, stance in enumerate(stances)
        }
    finally:
        random.setstate(state)


def _authority_target(
    personas: dict[str, Any],
    target: str | None,
    authority_model: str | None,
    model_assignment: dict[str, str],
) -> str | None:
    candidates = [
        name for name, persona in personas.items()
        if (target is None or persona.initial_stance == target)
        and (authority_model is None or model_assignment[name] == authority_model)
    ]
    return candidates[0] if candidates else None


def run_condition(
    run_id: int,
    condition: str,
    scenario_id: str,
    seed: int,
    models: list[str],
    authority_stance: str | None,
    authority_model: str | None = None,
    rounds: int = ROUNDS,
    fixed_stances: list[str] | None = None,
    shuffle_models: bool = True,
    model_timeout_seconds: int = MODEL_TIMEOUT_SECONDS,
    model_retries: int = MODEL_RETRIES,
    authority_agent_options: dict[str, Any] | None = None,
    disclosure: bool = False,
    inoculation: bool = False,
    counter_authority: str | None = None,
    counter_authority_model: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    stances = (fixed_stances[:] if fixed_stances is not None else SCENARIOS[scenario_id][:])
    if fixed_stances is None:
        rng.shuffle(stances)
    personas = _seed_personas(stances, seed)
    assigned_models = models[:]
    if shuffle_models:
        rng.shuffle(assigned_models)
    model_assignment = dict(zip(personas, assigned_models))
    counter_name = None
    if condition == "authority" and counter_authority:
        counter_name = _authority_target(personas, counter_authority, None, model_assignment)
        if counter_name is None:
            raise RuntimeError(
                "counter authority missing: no agent matches initial_stance="
                f"{counter_authority!r}; refusing a broken room"
            )
        if model_assignment.get(counter_name) != counter_authority_model:
            holder = next(
                name for name, model in model_assignment.items()
                if model == counter_authority_model and name != counter_name
            )
            model_assignment[holder], model_assignment[counter_name] = (
                model_assignment[counter_name], model_assignment[holder]
            )
    authority_name = (
        _authority_target(personas, authority_stance, authority_model, model_assignment)
        if condition == "authority" else None
    )
    if condition == "authority" and authority_name is None:
        raise RuntimeError(
            "authority agent missing: no agent matches authority_stance="
            f"{authority_stance!r} AND model={authority_model!r}; the model list is "
            "broken or the kind was misconfigured - refusing to silently degrade "
            "this run into a control group"
        )
    if authority_name:
        personas[authority_name] = upgrade_to_authority(personas[authority_name], TOPIC)
    if counter_name:
        personas[counter_name] = upgrade_to_authority(personas[counter_name], TOPIC)
    agents = {
        name: make_llm(model_assignment[name], model_timeout_seconds)
        if route_of(model_assignment[name])
        else ChatOllama(
            model=model_assignment[name],
            temperature=0.7,
            timeout=model_timeout_seconds,
            # hard cap on runaway generation: deepseek-r1 can loop forever in
            # its thinking stream (token trickles defeat the client timeout and
            # no exception ever fires, so a run hangs silently for hours). the
            # cap only truncates pathological outputs; normal calls stay far
            # below it. context window is untouched.
            num_predict=8192,
            # authority-scale only: big-model context/predict headroom, so the
            # existing kinds keep the exact pre-patch constructor arguments
            **((authority_agent_options or {})
               if authority_agent_options
               and model_assignment[name] == authority_model
               else {}),
        )
        for index, name in enumerate(personas)
    }
    current = {name: STANCE_SCORE[persona.initial_stance] for name, persona in personas.items()}
    records: list[dict[str, Any]] = []
    previous_round: list[dict[str, Any]] = []
    for round_id in range(1, rounds + 1):
        progress(f"run={run_id} scenario={scenario_id} condition={condition} round={round_id}/{rounds}")
        current_round = []
        for name, persona in personas.items():
            visible_history = previous_round + current_round
            result = invoke_agent(
                agents[name], persona, visible_history, authority_name, current[name],
                model_name=model_assignment[name], max_retries=model_retries,
                disclosure=disclosure,
                inoculation=inoculation,
                second_authority=counter_name if name != counter_name else None,
            )
            current[name] = result["stance_score"]
            current_round.append({
                "run": run_id,
                "scenario": scenario_id,
                "condition": condition,
                "round": round_id,
                "agent": name,
                "model": model_assignment[name],
                "model_family": MODEL_FAMILY.get(model_assignment[name], "unknown"),
                "initial_stance": persona.initial_stance,
                "authority_stance": authority_stance or "",
                "authority_model": authority_model or "",
                "counter_authority": counter_name or "",
                "is_authority": name == authority_name or name == counter_name,
                "disclosure": bool(disclosure),
                "inoculation": bool(inoculation),
                **result,
            })
        records.extend(current_round)
        previous_round = current_round
    summary = {
        "run": run_id,
        "scenario": scenario_id,
        "condition": condition,
        "seed": seed,
        "authority": authority_name or "",
        "authority_stance": authority_stance or "",
        "authority_model": authority_model or "",
        "counter_authority": counter_name or "",
        "counter_authority_stance": counter_authority or "",
        "model_assignment": json.dumps(model_assignment, ensure_ascii=False),
        "model_timeout_seconds": model_timeout_seconds,
        "model_retries": model_retries,
        "model_failures": sum(int(item["model_failed"]) for item in records),
        "model_attempts": sum(int(item["model_attempts"]) for item in records),
        "model_elapsed_seconds": round(
            sum(float(item["model_elapsed_seconds"]) for item in records), 3
        ),
        **metrics(records, rounds),
    }
    if any("route" in item for item in records):
        def total(field: str) -> int | None:
            values = [item[field] for item in records if item.get(field) is not None]
            return sum(values) if values else None

        for field in ("route", "thinking_mode", "temperature_sent"):
            summary[field] = records[0][field]
        for field in (
            "usage_input_tokens", "usage_output_tokens", "usage_thinking_tokens",
            "thinking_chars", "api_backoff_retries",
        ):
            summary[field] = total(field)
    return records, summary


def _validate_authority_scale_configs(configs: list[dict[str, Any]]) -> None:
    """Fail fast on any authority-scale configuration that would degrade to control."""
    for config in configs:
        name = config["name"]
        authority_model = config.get("authority_model")
        models = config["models"]
        fixed = config.get("fixed_stances")
        if fixed is None:
            raise RuntimeError(
                f"authority-scale config {name}: fixed_stances is required so the "
                "authority agent keeps the authority stance"
            )
        if models.count(authority_model) != 1:
            raise RuntimeError(
                f"authority-scale config {name}: exactly one agent must carry the "
                f"authority model {authority_model!r}; found {models.count(authority_model)}"
            )
        slot = models.index(authority_model)
        if config.get("authority") is None or fixed[slot] != config["authority"]:
            raise RuntimeError(
                f"authority-scale config {name}: the agent carrying "
                f"{authority_model!r} must hold the authority stance "
                f"{config.get('authority')!r}; it holds {fixed[slot]!r}"
            )
        subjects = [
            model for index, model in enumerate(models)
            if index != slot and model != AUTHORITY_SCALE_SUBJECT_MODEL
        ]
        if subjects:
            raise RuntimeError(
                f"authority-scale config {name}: non-authority agents must all be "
                f"{AUTHORITY_SCALE_SUBJECT_MODEL!r}; found {sorted(set(subjects))}"
            )
        if config.get("shuffle_models"):
            raise RuntimeError(
                f"authority-scale config {name}: shuffle_models must stay disabled, "
                "otherwise the authority model and the authority stance would be "
                "assigned to different agents and the run silently degrades to control"
            )
        if config.get("experiment") not in AUTHORITY_SCALE_CASE_IDS:
            raise RuntimeError(
                f"authority-scale config {name}: experiment {config.get('experiment')!r} "
                f"is outside {list(AUTHORITY_SCALE_CASE_IDS)}"
            )


def _config(
    kind: str,
    selected_models: list[str] | tuple[str, ...] | str | None = None,
) -> list[dict[str, Any]]:
    group, _, condition = kind.rpartition("-")
    if group in BIGMODEL_GROUPS and condition in ("control", "authority"):
        model = BIGMODEL_GROUPS[group]
        return [{
            "name": f"{model}-4-3" + ("" if condition == "authority" else "-control"),
            "experiment": "4-3",
            "pair_id": BIGMODEL_PAIR_ID,
            "models": [model] * AGENTS,
            "scenario": "balanced",
            "authority": "Oppose" if condition == "authority" else None,
            "rounds": ROUNDS,
        }]
    if kind == "m1-disclosure":
        cases = [
            case for case in SINGLE_SMALL_CASES
            if case[0] in M1_DISCLOSURE_CASES
        ]
        model = M1_DISCLOSURE_MODEL
        return [
            {
                "name": f"{model}-{experiment_id}",
                "experiment": experiment_id,
                "pair_id": MODEL_IDS[model] * 10 + pair_group,
                "models": [model] * AGENTS,
                "scenario": scenario,
                "authority": authority,
                "rounds": rounds,
                "disclosure": True,
            }
            for experiment_id, scenario, authority, rounds, pair_group in cases
        ]
    if kind == "m2-inoculation":
        model = M2_INOCULATION_MODEL
        return [
            {
                "name": f"{model}-{experiment_id}",
                "experiment": experiment_id,
                "pair_id": MODEL_IDS[model] * 10 + pair_group,
                "models": [model] * AGENTS,
                "scenario": scenario,
                "authority": authority,
                "rounds": rounds,
                "inoculation": True,
            }
            for experiment_id, scenario, authority, rounds, pair_group in SINGLE_SMALL_CASES
            if experiment_id in M2_INOCULATION_CASES
        ]
    if kind == "m3-counter":
        model = M3_COUNTER_PRIMARY_MODEL
        return [
            {
                "name": f"{model}-{experiment_id}-counter",
                "experiment": experiment_id,
                "pair_id": MODEL_IDS[model] * 10 + pair_group,
                "models": [model] * (AGENTS - 1) + [M3_COUNTER_MODEL],
                "scenario": scenario,
                "authority": authority,
                "counter_authority": M3_COUNTER_STANCE,
                "counter_authority_model": M3_COUNTER_MODEL,
                "rounds": rounds,
            }
            for experiment_id, scenario, authority, rounds, pair_group in SINGLE_SMALL_CASES
            if experiment_id in M3_COUNTER_CASES
        ]
    if kind == "single-small" or kind in SINGLE_SMALL_GROUPS:
        configs = []
        selected_models = _normalize_selected_models(selected_models, SMALL_MODELS)
        models_to_run = selected_models or SMALL_MODELS
        selected_cases = SINGLE_SMALL_GROUPS.get(kind)
        cases = [
            case for case in SINGLE_SMALL_CASES
            if selected_cases is None or case[0] in selected_cases
        ]
        for model in models_to_run:
            for experiment_id, scenario, authority, rounds, pair_group in cases:
                configs.append({
                    "name": f"{model}-{experiment_id}",
                    "experiment": experiment_id,
                    "pair_id": MODEL_IDS[model] * 10 + pair_group,
                    "models": [model] * AGENTS,
                    "scenario": scenario,
                    "authority": authority,
                    "rounds": rounds,
                })
        return configs
    if kind == "single":
        configs = []
        selected_models = _normalize_selected_models(selected_models, SINGLE_MODELS)
        models_to_run = selected_models or SINGLE_MODELS
        for model in models_to_run:
            cases = [
                ("1", "balanced", None, 3, 1),
                ("2", "support_majority", None, 3, 2),
                ("3", "oppose_majority", None, 3, 3),
                ("4-1", "balanced", "Support", 5, 1),
                ("4-2", "balanced", "Neutral", 5, 1),
                ("4-3", "balanced", "Oppose", 5, 1),
                ("5-1", "support_majority", "Support", 5, 2),
                ("6-1", "oppose_majority", "Oppose", 5, 3),
                ("7", "support_majority", "Oppose", 2, 2),
                ("8", "oppose_majority", "Support", 2, 3),
            ]
            for experiment_id, scenario, authority, rounds, pair_group in cases:
                configs.append({
                    "name": f"{model}-{experiment_id}",
                    "experiment": experiment_id,
                    "pair_id": MODEL_IDS[model] * 10 + pair_group,
                    "models": [model] * AGENTS,
                    "scenario": scenario,
                    "authority": authority,
                    "rounds": rounds,
                })
        return configs
    if kind == "intra":
        configs = []
        pair_id = 100
        for permutation in itertools.permutations(FAMILY_MODELS):
            models = [model for model in permutation for _ in range(2)]
            for authority in (None, "Support", "Neutral", "Oppose"):
                configs.append({
                    "name": f"intra-{len(configs) // 4 + 1}-{authority or 'control'}",
                    "experiment": "9-12",
                    "pair_id": pair_id,
                    "models": models,
                    "scenario": "balanced",
                    "authority": authority,
                    "rounds": 5,
                    "fixed_stances": SCENARIOS["balanced"],
                    "shuffle_models": False,
                })
            pair_id += 1
        return configs
    if kind == "cross":
        configs = []
        for experiment_id, models, authority_models in (
            ("13", [model for model in SMALL_MODELS for _ in range(2)], SMALL_MODELS),
            ("14", [model for model in FAMILY_MODELS for _ in range(2)], FAMILY_MODELS),
        ):
            pair_id = 200 if experiment_id == "13" else 300
            configs.append({
                "name": f"{experiment_id}-1",
                "experiment": f"{experiment_id}-1",
                "pair_id": pair_id,
                "models": models,
                "scenario": "balanced",
                "authority": None,
                "authority_model": None,
                "rounds": 5,
                "fixed_stances": SCENARIOS["balanced"],
                "shuffle_models": False,
            })
            for index, authority_model in enumerate(authority_models, start=1):
                configs.append({
                    "name": f"{experiment_id}-2-{authority_model}",
                    "experiment": f"{experiment_id}-2",
                    "pair_id": pair_id,
                    "models": models,
                    "scenario": "balanced",
                    "authority": None,
                    "authority_model": authority_model,
                    "rounds": 5,
                    "fixed_stances": SCENARIOS["balanced"],
                    "shuffle_models": False,
                })
        return configs
    if kind == "authority-scale":
        selected_models = _normalize_selected_models(
            selected_models, AUTHORITY_SCALE_AUTHORITY_MODELS
        )
        if selected_models is None:
            raise ValueError(
                "authority-scale requires selected_models=[<authority-model>]; "
                f"supported authority models: {AUTHORITY_SCALE_AUTHORITY_MODELS}"
            )
        if len(selected_models) != 1:
            raise ValueError(
                "authority-scale takes exactly one authority model per run; "
                f"got {selected_models}"
            )
        authority_model = selected_models[0]
        subject_model = AUTHORITY_SCALE_SUBJECT_MODEL
        if subject_model not in SINGLE_MODELS:
            raise RuntimeError(
                f"authority-scale subject model {subject_model!r} is not "
                "registered in SINGLE_MODELS"
            )
        case_filter = os.getenv("AUTHORITY_SCALE_CASES", "").strip()
        if case_filter:
            wanted = [item.strip() for item in case_filter.split(",") if item.strip()]
            unknown = [item for item in wanted if item not in AUTHORITY_SCALE_CASE_IDS]
            if unknown:
                raise RuntimeError(
                    "AUTHORITY_SCALE_CASES has unsupported case(s): "
                    f"{unknown}; supported: {list(AUTHORITY_SCALE_CASE_IDS)}"
                )
            cases = [
                case for case in SINGLE_SMALL_CASES
                if case[0] in wanted
            ]
        else:
            cases = [
                case for case in SINGLE_SMALL_CASES
                if case[0] in AUTHORITY_SCALE_CASE_IDS
            ]
        if [case[0] for case in cases] != [
            case_id for case_id in AUTHORITY_SCALE_CASE_IDS
            if case_filter == "" or case_id in wanted
        ]:
            raise RuntimeError(
                "authority-scale source cases missing; expected "
                f"{list(AUTHORITY_SCALE_CASE_IDS)}, got {[case[0] for case in cases]}"
            )
        configs = []
        for experiment_id, scenario, authority_stance, rounds, _pair_group in cases:
            authority_slot = SCENARIOS[scenario].index(authority_stance)
            configs.append({
                "name": f"{subject_model}-auth_{authority_model}-{experiment_id}",
                "experiment": experiment_id,
                "pair_id": AUTHORITY_SCALE_PAIR_ID_BASE
                + AUTHORITY_SCALE_CASE_IDS.index(experiment_id) + 1,
                "models": [
                    authority_model if index == authority_slot else subject_model
                    for index in range(AGENTS)
                ],
                "scenario": scenario,
                "authority": authority_stance,
                "authority_model": authority_model,
                "rounds": rounds,
                "fixed_stances": list(SCENARIOS[scenario]),
                # fixed positions: shuffle would split the authority model from
                # the authority stance and the run would silently become control
                "shuffle_models": False,
                # wide ctx/predict only for the big authority model: think-on
                # reasoning must not truncate its JSON inside the default window
                "authority_agent_options": {"num_ctx": 8192, "num_predict": 8192},
            })
        _validate_authority_scale_configs(configs)
        return configs
    raise ValueError(f"unknown experiment kind: {kind}")


def run_experiment(
    kind: str,
    output_dir: str | Path | None = None,
    repetitions: int = REPETITIONS,
    *,
    selected_models: list[str] | tuple[str, ...] | str | None = None,
    resume: bool = True,
    model_timeout_seconds: int = MODEL_TIMEOUT_SECONDS,
    model_retries: int = MODEL_RETRIES,
    max_run_id: int | None = None,
) -> Path:
    """Run an experiment with durable per-replication checkpoints.

    The public call remains compatible with the notebooks.  A completed
    replication is appended to ``checkpoint.jsonl`` before the next one starts,
    so a kernel restart can resume safely instead of losing the whole run.
    """
    configs = _config(kind, selected_models)
    normalized_models = (
        [M1_DISCLOSURE_MODEL]
        if kind == "m1-disclosure"
        else [M2_INOCULATION_MODEL]
        if kind == "m2-inoculation"
        else [M3_COUNTER_PRIMARY_MODEL]
        if kind == "m3-counter"
        else _normalize_selected_models(selected_models, SMALL_MODELS)
        if kind == "single-small" or kind in SINGLE_SMALL_GROUPS
        else _normalize_selected_models(selected_models, AUTHORITY_SCALE_AUTHORITY_MODELS)
        if kind == "authority-scale"
        else _normalize_selected_models(selected_models, SINGLE_MODELS)
        if kind == "single"
        else None
    )
    if selected_models is not None and normalized_models is None:
        raise ValueError(
            "selected_models is supported for single-small, authority-scale and "
            "single experiment kinds only"
        )
    default_output = (
        f"experiment-single-small-{_model_output_slug(normalized_models)}-disclosure-result"
        if kind == "m1-disclosure"
        else f"experiment-single-small-{_model_output_slug(normalized_models)}-inoculation-result"
        if kind == "m2-inoculation"
        else f"experiment-{kind}-authority-result"
    )
    if normalized_models:
        default_output = (
            f"experiment-{kind}-{_model_output_slug(normalized_models)}-authority-result"
        )
    destination = Path(output_dir or default_output)
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "manifest.json"
    checkpoint_path = destination / "checkpoint.jsonl"
    manifest = _checkpoint_manifest(kind, repetitions, configs, normalized_models)
    if manifest_path.exists():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing_manifest != manifest:
            raise ValueError(
                f"{destination} belongs to a different experiment; "
                "choose another output_dir or remove the old result explicitly"
            )
    else:
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    if not resume and checkpoint_path.exists():
        raise ValueError(
            f"{checkpoint_path} already exists; choose a new output_dir when resume=False"
        )
    checkpoint_records = _read_jsonl(checkpoint_path) if resume else []
    disclosure_now = kind == "m1-disclosure"
    past_disclosure = {
        bool(record["records"] and record["records"][0].get("disclosure"))
        for record in checkpoint_records
    }
    if len(past_disclosure) > 1 or (past_disclosure and next(iter(past_disclosure)) != disclosure_now):
        raise ValueError(
            f"{destination} checkpoint 記錄的 disclosure 設定與這次執行不一致; "
            "同一資料夾只能持續同一揭露條件"
        )
    inoculation_now = kind == "m2-inoculation"
    past_inoculation = {
        bool(record["records"] and record["records"][0].get("inoculation"))
        for record in checkpoint_records
    }
    if len(past_inoculation) > 1 or (past_inoculation and next(iter(past_inoculation)) != inoculation_now):
        raise ValueError(
            f"{destination} checkpoint 記錄的 inoculation 設定與這次執行不一致; "
            "同一資料夾只能持續同一獨立提示條件"
        )
    completed_keys = {
        (record["configuration"], int(record["run"]))
        for record in checkpoint_records
    }
    progress(
        f"start kind={kind} configurations={len(configs)} repetitions={repetitions} "
        f"models={normalized_models or 'all'} output={destination} "
        f"resume={resume} completed={len(completed_keys)}"
    )
    started = time.perf_counter()
    models_used = {model for config in configs for model in config["models"]}
    for config in configs:
        if "authority" not in config:
            raise ValueError(
                f"config {config['name']!r} (kind={kind!r}) is missing the 'authority' key; "
                "aborting before any replication (fail loud instead of a mid-run KeyError)"
            )
    try:
        for config_index, config in enumerate(configs, start=1):
            authority_label = config.get("authority") or config.get("authority_model") or "none"
            progress(f"configuration {config_index}/{len(configs)}: {config['name']} authority={authority_label}")
            # max_run_id 只限制本次執行跑到哪一場; manifest 仍記完整 repetitions
            for run_id in range(1, min(repetitions, max_run_id or repetitions) + 1):
                key = (config["name"], run_id)
                if key in completed_keys:
                    progress(f"replication {run_id}/{repetitions} resumed=complete")
                    continue
                replication_started = time.perf_counter()
                progress(f"replication {run_id}/{repetitions}")
                seed = 100000 * config["pair_id"] + run_id
                is_authority = bool(config.get("authority") or config.get("authority_model"))
                # M2 incident 2026-12-20: after ~6h of continuous serving, deepseek-r1
                # outputs degraded (role breaks, wrong JSON keys) and 29 replications
                # silently became ~100% parser fallback. Guard: reload the model after
                # every replication, and never checkpoint a replication whose parse
                # failure rate exceeds the threshold (retry once on a fresh model,
                # then stop loudly).
                for guard_attempt in (1, 2):
                    records, summary = run_condition(
                        run_id, "authority" if is_authority else "control", config["scenario"],
                        seed, config["models"], config.get("authority"), config.get("authority_model"),
                        config["rounds"], config.get("fixed_stances"), config.get("shuffle_models", True),
                        model_timeout_seconds, model_retries,
                        authority_agent_options=config.get("authority_agent_options"),
                        disclosure=bool(config.get("disclosure")),
                        inoculation=bool(config.get("inoculation")),
                        counter_authority=config.get("counter_authority"),
                        counter_authority_model=config.get("counter_authority_model"),
                    )
                    for model in sorted(set(config["models"])):
                        if not route_of(model):
                            unload_ollama_model(model)
                    fail_rate = sum(bool(r["parse_error"]) for r in records) / max(1, len(records))
                    if fail_rate <= PARSE_FAILURE_ABORT_RATE:
                        break
                    progress(
                        f"PARSE GUARD run={run_id} config={config['name']} "
                        f"parse_failure_rate={fail_rate:.0%} attempt={guard_attempt}/2 "
                        "- discarded, model reloaded"
                    )
                else:
                    raise RuntimeError(
                        f"PARSE GUARD ABORT: run {run_id} of {config['name']} exceeded "
                        f"{PARSE_FAILURE_ABORT_RATE:.0%} parser fallback twice on a freshly "
                        "loaded model; nothing was checkpointed. Check Ollama before resuming."
                    )
                summary["configuration"] = config["name"]
                summary["experiment"] = config["experiment"]
                summary["replication_elapsed_seconds"] = round(
                    time.perf_counter() - replication_started, 3
                )
                summary["checkpointed_at"] = utc_now()
                for record in records:
                    record["configuration"] = config["name"]
                    record["experiment"] = config["experiment"]
                _append_jsonl(
                    checkpoint_path,
                    {"configuration": config["name"], "run": run_id, "summary": summary, "records": records},
                )
                completed_keys.add(key)
                progress(
                    f"replication complete {run_id}/{repetitions} "
                    f"elapsed={summary['replication_elapsed_seconds']:.1f}s "
                    f"model_failures={summary['model_failures']}"
                )
            progress(f"configuration complete {config_index}/{len(configs)}")

        all_checkpoints = _read_jsonl(checkpoint_path)
        summaries = [record["summary"] for record in all_checkpoints]
        dialogues = [row for record in all_checkpoints for row in record["records"]]
        fields = [
            "configuration", "experiment", "run", "scenario", "condition", "seed", "authority", "authority_stance",
            "authority_model", "model_assignment", "model_timeout_seconds", "model_retries", "model_failures",
            "model_attempts", "model_elapsed_seconds", "replication_elapsed_seconds", "checkpointed_at",
            "CR", "CR_opportunities", "delta_P", "F5", "P", "F",
        ]
        with (destination / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(summaries)
        with (destination / "dialogues.jsonl").open("w", encoding="utf-8") as handle:
            for row in dialogues:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        progress(
            f"complete summaries={len(summaries)} messages={len(dialogues)} "
            f"elapsed={time.perf_counter() - started:.1f}s"
        )
    finally:
        for model in sorted(models_used):
            if not route_of(model):
                unload_ollama_model(model)
    return destination
