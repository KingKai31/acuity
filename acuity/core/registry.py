"""Family auto-discovery and selftest hook collection."""

from __future__ import annotations

import importlib
import logging
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass

from acuity.core.errors import RegistryError, UsageError
from acuity.families.base import Family

log = logging.getLogger(__name__)

SelftestHook = Callable[[], tuple[bool, str]]


@dataclass(frozen=True, slots=True)
class Discovery:
    families: dict[str, Family]
    errors: dict[str, str]  # module name -> message
    hooks: dict[str, SelftestHook]


def discover(
    package: str = "acuity.families",
    extra: tuple[str, ...] = ("acuity.psychophysics", "acuity.eval"),
) -> Discovery:
    """Register subpackages exposing FAMILY (plus ``_dummy``); a broken one is only reported."""
    root = importlib.import_module(package)
    modules = [(f"{package}.{m.name}", m.ispkg) for m in pkgutil.iter_modules(root.__path__)]
    modules += [(name, False) for name in extra]
    found = Discovery({}, {}, {})
    for name, is_package in sorted(modules):
        try:
            module = importlib.import_module(name)
        except Exception as exc:
            found.errors[name] = f"{type(exc).__name__}: {exc}"
            log.warning("failed to import %s: %s", name, found.errors[name])
            continue
        hook = getattr(module, "selftest_hook", None)
        if hook is not None:
            found.hooks[name] = hook
        family = getattr(module, "FAMILY", None)
        registrable = name.startswith(f"{package}.") and (is_package or name.endswith("._dummy"))
        if family is None or not registrable:
            continue
        if not isinstance(family, Family):
            found.errors[name] = "FAMILY does not implement the Family protocol"
        elif family.name in found.families:
            found.errors[name] = f"duplicate family name {family.name!r}"
        else:
            found.families[family.name] = family
    return found


def all_families() -> dict[str, Family]:
    return discover().families


def get(name: str) -> Family:
    found = discover()
    if name in found.families:
        return found.families[name]
    for module, message in found.errors.items():
        if module.rsplit(".", 1)[-1] == name:
            raise RegistryError(f"family {name!r} failed to load: {message}")
    raise UsageError(f"unknown family {name!r}; available: {sorted(found.families)}")
