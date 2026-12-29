"""Worker factory for native-prefix, TP-prefix and unified RedKnot arms."""
from collections.abc import Mapping


def create_native_handler(cfg):
    if not isinstance(cfg,Mapping):
        raise TypeError('Native worker handler config must be an explicit mapping')
    strategy=cfg.get('strategy')
    if strategy in ('native_prefix','prefix_only','baseline'):
        return None
    if strategy not in ('tp_prefix','redknot'):
        raise ValueError('Unknown native head runtime strategy: '+str(strategy))
    from .native_forward_runtime import NativeUnifiedHandler
    return NativeUnifiedHandler(dict(cfg))
