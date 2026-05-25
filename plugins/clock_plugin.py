from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from plugins.base import BasePlugin


class ClockPlugin(BasePlugin):
    name = "clock_plugin"

    async def provide_context(self, user_text: str):
        tz = self.context.config.get("app.timezone", "America/Sao_Paulo")
        try:
            tzinfo = ZoneInfo(tz)
        except ZoneInfoNotFoundError:
            if tz == "America/Sao_Paulo":
                tzinfo = timezone(timedelta(hours=-3), name=tz)
            else:
                tzinfo = datetime.now().astimezone().tzinfo

        now = datetime.now(tzinfo)
        return {"local_time": now.isoformat(), "timezone": tz}


PLUGIN_CLASS = ClockPlugin
