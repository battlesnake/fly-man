"""Shared Tallinn clock policy for autonomous batches and local alarms."""
from datetime import time
from zoneinfo import ZoneInfo

ZONE = ZoneInfo('Europe/Tallinn')
START = time(0, 30)
WIND_DOWN = time(8, 15)
COMPUTE_END = time(8, 25)
END = time(8, 30)


def local_clock(now):
    if now.tzinfo is None:
        raise ValueError('An aware time is required')
    return now.astimezone(ZONE).time().replace(tzinfo=None)


def in_night_window(now):
    return START <= local_clock(now) < END


def accepts_new_batch(now):
    return START <= local_clock(now) < WIND_DOWN


def compute_deadline(now):
    return now.astimezone(ZONE).replace(hour=COMPUTE_END.hour, minute=COMPUTE_END.minute,
                                      second=0, microsecond=0)
