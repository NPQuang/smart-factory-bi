"""Per-run view context: who is logged in and which global slice is selected."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from bi_app.config import ROLE_ADMIN, ROLE_ENGINEER, ROLE_EXEC


@dataclass
class ViewContext:
    user: dict
    machines: pd.DataFrame          # machines in the user's scope AND the sidebar filter
    start: date
    end: date
    shifts: tuple[str, ...]
    settings: dict[str, str]
    data_min: date
    data_max: date
    extra: dict = field(default_factory=dict)

    @property
    def machine_ids(self) -> tuple[str, ...]:
        return tuple(self.machines["machine_id"])

    @property
    def role(self) -> str:
        return self.user["role"]

    @property
    def is_admin(self) -> bool:
        return self.role == ROLE_ADMIN

    @property
    def can_schedule(self) -> bool:
        return self.role in (ROLE_ADMIN, ROLE_ENGINEER)

    @property
    def can_simulate_roi(self) -> bool:
        return self.role in (ROLE_ADMIN, ROLE_EXEC)

    def setting(self, key: str, cast=float):
        return cast(self.settings[key])
