from .srx_configurer import DEFAULT_PHASE_INDEX, DEFAULT_SRX_CONFIG, SRXConfigurer


class CAConfig(SRXConfigurer):
    """Backward-compatible name for the JSON SRX configurer."""


__all__ = ["CAConfig", "SRXConfigurer", "DEFAULT_PHASE_INDEX", "DEFAULT_SRX_CONFIG"]
