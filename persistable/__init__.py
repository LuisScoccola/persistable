from .persistable import Persistable, FilteredGraph

_CORE_EXPORTS = ("Persistable", "FilteredGraph")


def __getattr__(name):
    if name not in {"PersistableInteractive", "__all__"}:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    try:
        from .persistable_interactive import PersistableInteractive
    except ModuleNotFoundError as exc:
        if exc.name not in {"dash", "plotly", "click"}:
            raise
        if name == "__all__":
            return _CORE_EXPORTS
        raise ImportError(
            "Install persistable-clustering[interactive] to use PersistableInteractive."
        ) from exc

    globals()["PersistableInteractive"] = PersistableInteractive
    if name == "__all__":
        return (*_CORE_EXPORTS, "PersistableInteractive")
    return PersistableInteractive
