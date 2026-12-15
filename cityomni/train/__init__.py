import importlib
from typing import Any

_EXPORTS = {
    'SPECIAL_TOKENS': 'cityomni.train.common',
    'ST_MODULE_KEYS': 'cityomni.train.common',
    'set_seed': 'cityomni.train.common',
    'get_lora_target_modules': 'cityomni.train.common',
    'build_model_and_template': 'cityomni.train.common',
    'build_mixed_streams': 'cityomni.train.common',
    'compute_multitask_loss': 'cityomni.train.common',
    'evaluate_mixed': 'cityomni.train.common',
    'save_checkpoint': 'cityomni.train.common',
    'FLOW_D_IN': 'cityomni.train.train_flow_head',
    'FlowHead': 'cityomni.train.train_flow_head',
    'FlowHeadNoBias': 'cityomni.train.train_flow_head',
    'time_features': 'cityomni.train.train_flow_head',
    'split_flow_bounds': 'cityomni.train.train_flow_head',
    'load_flow_dataset': 'cityomni.train.train_flow_head',
    'build_window_features': 'cityomni.train.train_flow_head',
    'masked_raw_metrics': 'cityomni.train.train_flow_head',
    'TRAJ_FEATURE_DIM': 'cityomni.train.train_traj_head',
    'CenterScorer': 'cityomni.train.train_traj_head',
    'split_row_bounds': 'cityomni.train.train_traj_head',
    'load_traj_city': 'cityomni.train.train_traj_head',
    'extract_step_features': 'cityomni.train.train_traj_head',
    'extract_row_samples': 'cityomni.train.train_traj_head',
    'build_city_samples': 'cityomni.train.train_traj_head',
    'POI_FEATURE_DIM': 'cityomni.train.train_poi_head',
    'POIScorer': 'cityomni.train.train_poi_head',
    'haversine_km_vec': 'cityomni.train.train_poi_head',
    'is_lonlat': 'cityomni.train.train_poi_head',
    'load_poi_city': 'cityomni.train.train_poi_head',
    'compute_train_stats': 'cityomni.train.train_poi_head',
    'build_candidate_features': 'cityomni.train.train_poi_head',
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module = importlib.import_module(_EXPORTS[name])
        return getattr(module, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
