if __package__:
    from .comfyui_spectrum_h3.nodes import (
        NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS,
        SpectrumApplyMiniMaxH3,
        SpectrumMiniMaxH3ResidualCache,
    )
else:
    from comfyui_spectrum_h3.nodes import (
        NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS,
        SpectrumApplyMiniMaxH3,
        SpectrumMiniMaxH3ResidualCache,
    )

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "SpectrumApplyMiniMaxH3",
    "SpectrumMiniMaxH3ResidualCache",
]
