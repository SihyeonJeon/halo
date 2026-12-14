"""Halo registry adapter for the same executable records used by the scorer."""

import json
from functools import lru_cache
from pathlib import Path

from budget import budget_tools, priority_reward, training_curriculum
from direct import DirectEpisode, distractors
from hard_records import hard_tools, load
from long_chains import CERTIFICATE_TOOLS, has_certificate_tasks
from records import Episode, Task, generate, penalties, tools_for

from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_keys import COMPLETED_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome
from halo.environments.registry import register_environment
from halo.environments.tools.accounting import TOTAL_TOOL_CALLS_KEY
from halo.inference.response import ENGINE_CUT_FINISH_REASONS


@lru_cache(maxsize=4)
def task_bank(split, item_seed, count):
    return {task.id: task for task in generate(split, item_seed, count)}


class RecordEnvironment(EnvironmentBase):
    DEFAULT_MAX_TURNS = 8
    SHAPING_COMPONENTS = ("excess_calls", "tool_errors", "fabricated_arguments")

    def __init__(
        self,
        split="train",
        item_seed=211,
        count=1152,
        direct_tasks=None,
        budget_priority=False,
        curriculum_tasks=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.split = split
        self.budget_priority = budget_priority
        if budget_priority and split != "train":
            raise ValueError("The budget curriculum is training-only")
        self.tasks = (
            {t.id: t for t in training_curriculum(item_seed, count)}
            if budget_priority
            else task_bank(split, item_seed, count)
        )
        self.curriculum = bool(curriculum_tasks)
        self.certificate_tasks = False
        if self.curriculum:
            if split != "train" or budget_priority:
                raise ValueError("The hard curriculum uses the original training reward")
            harder = {t.id: t for t in load(curriculum_tasks)}
            if self.tasks.keys() & harder.keys():
                raise ValueError("Hard records cannot alias the original task IDs")
            self.tasks = {**self.tasks, **harder}
            self.certificate_tasks = has_certificate_tasks(harder.values())
        self.direct = {}
        if direct_tasks:
            if split != "train":
                raise ValueError("Direct-answer exercises are training-only")
            self.direct = {row["item_id"]: row for row in map(json.loads, Path(direct_tasks).read_text().splitlines())}

    def get_tools_schema(self):
        base = budget_tools() if self.budget_priority else tools_for(self.split)
        if self.curriculum:
            base += hard_tools(self.split)
        if self.certificate_tasks:
            base += CERTIFICATE_TOOLS
        return base + (distractors() if self.direct else [])

    def _reset_single(self, prompt, context=None):
        identifier = (context or {})["record_task_id"]
        if identifier in self.direct:
            row = self.direct[identifier]
            task = Task(identifier, row["kind"], "general-training", self.split, row["messages"], {}, (), (), ())
            episode = DirectEpisode(task, row)
        else:
            task = self.tasks[identifier]
            episode = Episode(task)
        return self._init_trajectory(task.prompt, context, extra_info={"record_episode": episode})

    def _step_single(self, trajectory, action, context=None):
        episode = trajectory.info["record_episode"]
        finish = (context or {}).get("finish_reason")
        cut = finish in ENGINE_CUT_FINISH_REASONS
        replies = episode.step(trajectory.last_assistant_message().to_dict(), "length" if cut else finish or "stop")
        for reply in replies:
            trajectory.add_message(Message.from_dict(reply))
        stats = episode.metrics()
        return StepOutcome(
            trajectory,
            0.0,
            episode.finished,
            cut,
            {
                COMPLETED_KEY: episode.finished and not cut,
                TOTAL_TOOL_CALLS_KEY: stats["calls"],
                "record_stats": stats,
            },
        )

    def _grade_episode(self, trajectory, context=None):
        episode = trajectory.info.pop("record_episode")
        stats = episode.metrics()
        success = trajectory.info[COMPLETED_KEY] and stats["success"]
        if self.budget_priority:
            return EpisodeGrade(priority_reward(stats, success))
        return EpisodeGrade(float(success), penalties(stats))

    def rollout_metrics(self, trajectory):
        return {
            **super().rollout_metrics(trajectory),
            **{f"outcome/{key}": float(value) for key, value in trajectory.info.get("record_stats", {}).items()},
        }


register_environment("record_efficiency", lambda config: RecordEnvironment(**config))
