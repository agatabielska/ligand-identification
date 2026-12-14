# Adapted from https://github.com/jkarolczak/ligand-classification
from pathlib import Path

from models.sparse import MinkLoc3Dv2
from models.sparse.MinkLoc3Dv2.misc.utils import ModelParams
from models.sparse.MinkLoc3Dv2.models.model_factory import model_factory

_DEFAULT_MINKLOC_CFG = (
    Path(__file__).resolve().parents[2] / "cfg" / "models" / "minkloc3dv2.yaml"
)


def minkloc3dv2(overrides=None) -> MinkLoc3Dv2:
    minkloc_params = ModelParams(str(_DEFAULT_MINKLOC_CFG))
    for name, value in (overrides or {}).items():
        if name in {"planes", "layers"}:
            value = tuple(int(item) for item in value)
        elif name in {"output_dim", "input_dim", "feature_size", "num_top_down", "conv0_kernel_size"}:
            value = int(value)
        setattr(minkloc_params, name, value)
    model = model_factory(minkloc_params)
    return model
