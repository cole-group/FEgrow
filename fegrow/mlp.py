"""Load any OpenMM-ML machine-learned potential (MLP) for the ligand intramolecular energy."""

import logging
import warnings
from typing import Any, Optional

import openmm
import pooch
from openmm import app
from openmmml import MLPotential

logger = logging.getLogger(__name__)

__all__ = ["get_mlp", "create_mixed_system"]

_EGRET1_MODEL_URL = (
    "https://github.com/rowansci/egret-public/raw/227d6641e6851"
    "eb1037d48712462e4ce61c1518f/compiled_models/EGRET_1.model"
)
_EGRET1_MODEL_HASH = "e674f134fd463c11f78fab182419bed8e0b5e1485ca4cad006fd327f9b8bf1ca"


def _load_egret_1(**kwargs: Any) -> MLPotential:
    """Download (once) the Egret-1 MACE model file and load it."""
    model_path = pooch.retrieve(
        url=_EGRET1_MODEL_URL,
        known_hash=_EGRET1_MODEL_HASH,
        path=pooch.os_cache("fegrow"),
    )
    return MLPotential("mace", modelPath=model_path, **kwargs)


def get_mlp(name: str, **kwargs: Any) -> MLPotential:
    """
    Get an OpenMM-ML potential.

    Args:
        name:
            Any model name known to the installed OpenMM-ML, for example "ani2x",
            "mace-off23-small", "aimnet2", "aceff-2.0", "orb-v3-conservative-omol" or "ase".
            "egret-1" is also accepted: fegrow downloads the Egret-1 model and loads it with MACE.
        kwargs:
            Keyword arguments passed to ``openmmml.MLPotential``, for example ``modelPath``.
    """
    if name == "egret-1":
        return _load_egret_1(**kwargs)
    return MLPotential(name, **kwargs)


def create_mixed_system(
    name: str,
    topology: app.Topology,
    system: openmm.System,
    atoms: list[int],
    charge: int,
    device: Optional[str] = None,
    potential_kwargs: Optional[dict[str, Any]] = None,
    system_kwargs: Optional[dict[str, Any]] = None,
) -> openmm.System:
    """
    Create a system where the MLP models the interactions between ``atoms``.

    The ligand charge and the torch device are passed to ``createMixedSystem`` unless
    ``system_kwargs`` already sets them. For ``name="ase"`` the charge is not passed:
    give it in ``system_kwargs`` in the form the ASE calculator needs.

    Args:
        name: The OpenMM-ML model name, see `get_mlp`.
        topology: The topology of the full system.
        system: The MM system.
        atoms: The indices of the atoms modelled with the MLP.
        charge: The total formal charge of ``atoms``.
        device: The torch device, for example "cpu" or "cuda". None lets OpenMM-ML choose.
        potential_kwargs: Keyword arguments passed to ``openmmml.MLPotential``.
        system_kwargs: Keyword arguments passed to ``MLPotential.createMixedSystem``.
    """
    system_kwargs = dict(system_kwargs or {})

    if device is not None:
        system_kwargs.setdefault("device", device)

    if name != "ase":
        system_kwargs.setdefault("charge", charge)
    elif charge != 0:
        warnings.warn(
            "For ligand_intramolecular_mlp='ase', fegrow does not pass the ligand charge "
            "to OpenMM-ML. Give it in mlp_system_kwargs in the form your calculator needs "
            "(for example under 'info'). Note that this value is used for every ligand.",
            UserWarning,
            stacklevel=2,
        )

    potential = get_mlp(name, **(potential_kwargs or {}))
    return potential.createMixedSystem(topology, system, atoms, **system_kwargs)
