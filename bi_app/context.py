"""ViewContext: everything a page needs to know about the current run.

It holds the logged-in user, the machines and dates picked in the sidebar,
and the Admin settings. Pages receive it as their only argument.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from bi_app.config import ROLE_ADMIN, ROLE_ENGINEER, ROLE_EXEC


def as_date_range(picked, fallback: tuple[date, date]) -> tuple[date, date]:
    """st.date_input returns only one date while the user is still choosing; use the fallback then."""
    if isinstance(picked, tuple) and len(picked) == 2:
        return picked
    return fallback


@dataclass
class ViewContext:
    user: dict                    # row of dim_users (without the password hash)
    machines: pd.DataFrame        # machines the user may see AND selected in the sidebar
    start: date                   # global date filter
    end: date
    shifts: tuple[str, ...]       # selected shifts
    settings: dict[str, str]      # Admin thresholds (app_settings)
    data_min: date                # first and last day available in the Gold layer
    data_max: date

    @property
    def machine_ids(self) -> tuple[str, ...]:
        """Selected machine ids, as a tuple (hashable, so it works with st.cache_data)."""
        return tuple(self.machines["machine_id"])

    @property
    def role(self) -> str:
        return self.user["role"]

    @property
    def is_admin(self) -> bool:
        return self.role == ROLE_ADMIN

    @property
    def can_schedule(self) -> bool:
        """Engineers and Admins can schedule inspections."""
        return self.role in (ROLE_ADMIN, ROLE_ENGINEER)

    @property
    def can_simulate_roi(self) -> bool:
        """Executives and Admins see the ROI simulator."""
        return self.role in (ROLE_ADMIN, ROLE_EXEC)

    def setting(self, key: str, cast=float):
        """Read an Admin setting converted to a number, e.g. ctx.setting('alert_threshold')."""
        return cast(self.settings[key])
