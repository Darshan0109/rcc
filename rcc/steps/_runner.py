"""Decorator that lets a step be switched off from the configuration."""
import functools

from rcc import config as cfg


def step(skip_if=None):
    """Run the step unless the configuration flag named in `skip_if` is True."""
    def decorate(fn):
        @functools.wraps(fn)
        def run():
            if skip_if and getattr(cfg, skip_if):
                print(f"[SKIP] {skip_if} is True")
                return None
            return fn()
        run.skip_if = skip_if
        return run
    return decorate
