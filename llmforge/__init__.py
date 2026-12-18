"""Public framework API, with lazy imports for optional compute backends."""
__all__ = ["Forge", "ModelConfig", "PretrainConfig", "get_config", "pack_tokens"]


def __getattr__(name):
    if name in {"ModelConfig", "get_config"}:
        from src import config
        return getattr(config, name)
    if name in {"Forge", "PretrainConfig", "pack_tokens"}:
        from . import core
        return getattr(core, name)
    raise AttributeError(name)
