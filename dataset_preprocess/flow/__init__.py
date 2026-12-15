import importlib

__all__ = [
    "merge_geo_with_dyna",
    "build_graph_flow_dataset",
    "build_grid_flow_dataset",
]

_EXPORT_MAP = {
    "merge_geo_with_dyna": ".merge_geo_dyna",
    "build_graph_flow_dataset": ".build_graph_flow",
    "build_grid_flow_dataset": ".build_grid_flow",
}


def __getattr__(name):
    if name in _EXPORT_MAP:
        module = importlib.import_module(_EXPORT_MAP[name], __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
