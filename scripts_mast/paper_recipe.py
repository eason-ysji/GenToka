"""Global batch sizes, stage lengths and learning rates for GenToka and Scratch.

The diffusion model has no trainable parameters in the modality_heads group.

get_recipe builds a plain dictionary that can be inspected before loading data.
apply_paper_recipe copies its batch size, stage lengths and learning rates into
the experiment configuration. Scalar rates use the group order in LR_KEYS.
For example, get_recipe("finetune", "3-2") produces a global batch of 256;
in the second stage the backbone rate is 0.0002 with six warmup epochs.
"""
from __future__ import annotations

import argparse
import json
from typing import Any

PROFILES = ("standard", "paper-large")
TASKS = tuple(
    f"task_{group}-{task}"
    for group, count in ((1, 3), (2, 3), (3, 3), (4, 5), (5, 3), (6, 3))
    for task in range(1, count + 1)
)
LR_KEYS = ("token_encoder", "backbone", "modality_heads", "output_adapters")

# Stage-two backbone learning rates by task.
_STANDARD_BB = {
    "task_1-3": 1e-4,
    "task_2-3": 2e-4,
    "task_3-2": 2e-4,
    "task_3-3": 3e-4,
    "task_4-1": 4e-4,
}

_PAPER_BB = {
    "task_1-3": 2e-4,
    "task_2-3": 4e-4,
    "task_3-2": 4e-4,
    "task_3-3": 6e-4,
    "task_4-1": 4e-4 * 1.5,
    **{f"task_4-{i}": 7.5e-4 for i in range(2, 6)},
    **{f"task_6-{i}": 7.5e-4 for i in range(1, 4)},
}


def _stage(name: str, epochs: int, rates: tuple[float, ...], bb_warmup: int = 0) -> dict[str, Any]:
    """Attach optimizer group names to one stage's ordered rates.

    A group rate applies to that group across all devices. bb_warmup counts
    epochs at the start of this stage and affects the backbone schedule only.
    """
    return {
        "name": name,
        "epochs": epochs,
        "lr": dict(zip(LR_KEYS, rates)),
        "backbone_warmup_epochs": bb_warmup,
    }


def get_recipe(
    phase: str, task: str | None = None, profile: str = "standard",
) -> dict[str, Any]:
    """Return the global batch size and optimizer group learning rates for each stage.

    GenToka and Scratch share a task recipe. The stage freeze flags live in
    configs/common/finetune.yaml, so the same rates apply to either initialization.

    Parameters
    ----------
    phase
        Pretraining selects a single main stage. Fine-tuning selects both
        downstream stages and requires a task ID.
    task
        Downstream task ID, for example "task_3-2" or "3-2".
    profile
        "standard" or "paper-large". The task and profile together determine
        global batch size and per-stage rates. GPU count is resolved by the loader.

    Returns
    -------
    dict
        Run selectors, global batch size and an ordered list of stages. Each
        stage has its epoch count, a named learning-rate map and backbone warmup.
    """
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile {profile!r}; expected one of {PROFILES}.")
    large = profile == "paper-large"
    if phase == "pretrain":
        return {
            "phase": phase, "task": task, "profile": profile,
            "batch_size": 2048 if large else 512,
            "stages": [_stage("pretrain_main", 250, (
                (4e-3, 1e-3, 4e-3, 4e-3) if large else (1e-3, 5e-4, 1e-3, 1e-3)
            ))],
        }

    if phase != "finetune":
        raise ValueError(f"Unknown phase {phase!r}; expected pretrain or finetune.")
    if isinstance(task, str) and not task.startswith("task_"):
        task = f"task_{task}"
    if task not in TASKS:
        raise ValueError(f"Unknown downstream task {task!r}; expected one of {TASKS}.")
    group4 = task.startswith("task_4-")
    if large:
        batch_size = 1024 if group4 else 2048
        bb = _PAPER_BB.get(task, 1e-3)
        tok, heads, out = (1e-3, 2e-3, 1e-2) if group4 else (2e-3, 4e-3, 2e-2)
    else:
        batch_size = 256 if group4 or task == "task_3-2" else 512
        bb = _STANDARD_BB.get(task, 5e-4)
        tok, heads, out = 5e-4, 1e-3, 5e-3
    # The first stage updates the signal interfaces. In the second, the token
    # encoder is fixed and the backbone warms up while the output adapters keep training.
    return {
        "phase": phase, "task": task, "profile": profile, "batch_size": batch_size,
        "stages": [
            _stage("ft_heads", 25, (tok, 0.0, heads, out)),
            _stage("ft_full", 75, (0.0, bb, heads, out), 6),
        ],
    }


def apply_paper_recipe(
    cfg_mmt: Any, *, phase: str, task: str | None = None, profile: str = "standard",
) -> dict[str, Any]:
    """Apply the plan to a new experiment's raw config, before explicit overrides.

    This intentionally leaves data, model, optimizer type, freezing, weight decay
    and validation settings to the normal experiment configuration. Do not apply
    it to a resumed run: resume must retain its saved immutable configuration.
    """
    raw = cfg_mmt if isinstance(cfg_mmt, dict) else cfg_mmt.raw
    plan = get_recipe(phase, task, profile)
    stages = raw["train"]["stages"]
    if [stage["name"] for stage in stages] != [stage["name"] for stage in plan["stages"]]:
        raise ValueError("Recipe stage names do not match the experiment configuration.")
    # The loader divides the global batch across GPU processes when DDP is enabled.
    raw["loader"]["batch_size"] = plan["batch_size"]
    for actual, expected in zip(stages, plan["stages"]):
        actual["epochs"] = expected["epochs"]
        actual["optimizer"]["lr"] = expected["lr"].copy()
        sched = actual.setdefault("scheduler", {})
        if expected["backbone_warmup_epochs"]:
            sched["backbone_warmup_epochs"] = expected["backbone_warmup_epochs"]
        else:
            sched.pop("backbone_warmup_epochs", None)
    return plan


def apply_recipe(raw: Any, phase: str, task: str | None = None, profile: str = "standard") -> dict[str, Any]:
    """Equivalent positional-call shorthand for apply_paper_recipe."""
    return apply_paper_recipe(raw, phase=phase, task=task, profile=profile)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("pretrain", "finetune"))
    parser.add_argument("--task", default=None, help="Downstream ID, e.g. task_4-1 or 4-1.")
    parser.add_argument("--profile", default="standard", choices=PROFILES)
    args = parser.parse_args()
    if args.phase == "finetune" and args.task is None:
        parser.error("--task is required for finetune.")
    print(json.dumps(get_recipe(args.phase, args.task, args.profile), indent=2))


if __name__ == "__main__":
    main()
