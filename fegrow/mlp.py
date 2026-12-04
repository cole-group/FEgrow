"""Load any OpenMM-ML machine-learned potential (MLP) for the ligand intramolecular energy."""

import logging
import warnings
from typing import Any, Optional

import openmm
from openmm import app
from openmmml import MLPotential

logger = logging.getLogger(__name__)

__all__ = ["create_mixed_system"]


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
        name:
            Any model name known to the installed OpenMM-ML, for example "ani2x",
            "mace-off23-small", "aimnet2", "aceff-2.0", "orb-v3-conservative-omol" or "ase".
            You must install the packages that the chosen model needs (for example
            ``mace-torch`` for MACE models): fegrow only installs what ANI-2x needs.
            With "ase" you can use your own ASE calculator: give it as ``calculator``
            in ``system_kwargs``.
        topology: The topology of the full system.
        system: The MM system.
        atoms: The indices of the atoms modelled with the MLP.
        charge: The total formal charge of ``atoms``.
        device: The torch device, for example "cpu" or "cuda". None lets OpenMM-ML choose.
        potential_kwargs:
            Keyword arguments passed to ``openmmml.MLPotential``, for example ``modelPath``.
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

    potential = MLPotential(name, **(potential_kwargs or {}))
    return potential.createMixedSystem(topology, system, atoms, **system_kwargs)
