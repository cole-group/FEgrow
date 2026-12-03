"""Tests for the mlp module."""

import importlib.util
from unittest.mock import MagicMock, patch

import openmm
import pytest
from openff.toolkit import Molecule
from openmmml import MLPotential

from fegrow.mlp import create_mixed_system, get_mlp

# Models checked end to end, with the package each one needs.
MODELS_TO_TEST = {
    "ani2x": "torchani",
    "mace-off23-small": "mace",
    "aceff-2.0": "torchmdnet",
    "orb-v3-conservative-omol": "orb_models",
}


def _skip_if_unavailable(name: str, package: str) -> None:
    if name not in MLPotential._implFactories:
        pytest.skip(f"{name} is not registered in the installed OpenMM-ML")
    if importlib.util.find_spec(package) is None:
        pytest.skip(f"{name} needs the {package} package")


def _mm_system(n_particles: int) -> openmm.System:
    system = openmm.System()
    for _ in range(n_particles):
        system.addParticle(1.0)
    return system


@pytest.mark.parametrize("name,package", MODELS_TO_TEST.items())
def test_models_create_mixed_system(name, package):
    """Each model adds a force for the ligand to an MM system."""
    _skip_if_unavailable(name, package)

    mol = Molecule.from_smiles("CCO")
    topology = mol.to_topology().to_openmm()
    system = _mm_system(mol.n_atoms)

    mixed = create_mixed_system(
        name,
        topology,
        system,
        list(range(mol.n_atoms)),
        charge=0,
        device="cpu",
    )

    assert mixed.getNumParticles() == mol.n_atoms
    assert mixed.getNumForces() > system.getNumForces()


def test_get_mlp_passes_kwargs():
    with patch("fegrow.mlp.MLPotential") as mock_potential:
        get_mlp("custom-model", modelPath="my.model")
    mock_potential.assert_called_once_with("custom-model", modelPath="my.model")


def test_get_mlp_egret_downloads_model():
    with (
        patch(
            "fegrow.mlp.pooch.retrieve", return_value="/cache/EGRET_1.model"
        ) as retrieve,
        patch("fegrow.mlp.MLPotential") as mock_potential,
    ):
        get_mlp("egret-1")

    retrieve.assert_called_once()
    assert {"url", "known_hash", "path"} <= retrieve.call_args.kwargs.keys()
    mock_potential.assert_called_once_with("mace", modelPath="/cache/EGRET_1.model")


class TestCreateMixedSystem:
    @pytest.fixture
    def mock_get_mlp(self):
        with patch("fegrow.mlp.get_mlp") as mock:
            mock.return_value = MagicMock()
            yield mock

    def _call(self, name="custom-model", **kwargs):
        defaults = dict(topology="top", system="sys", atoms=[0, 1], charge=0)
        return create_mixed_system(name, **{**defaults, **kwargs})

    def _system_kwargs(self, mock_get_mlp):
        return mock_get_mlp.return_value.createMixedSystem.call_args.kwargs

    def test_forwards_kwargs(self, mock_get_mlp):
        self._call(
            charge=1,
            device="cpu",
            potential_kwargs={"modelPath": "my.model"},
            system_kwargs={"precision": "double"},
        )

        mock_get_mlp.assert_called_once_with("custom-model", modelPath="my.model")
        mock_get_mlp.return_value.createMixedSystem.assert_called_once_with(
            "top", "sys", [0, 1], precision="double", charge=1, device="cpu"
        )

    def test_no_device_by_default(self, mock_get_mlp):
        self._call()
        assert "device" not in self._system_kwargs(mock_get_mlp)

    def test_user_system_kwargs_win(self, mock_get_mlp):
        system_kwargs = {"charge": 2, "device": "cuda:1"}
        self._call(charge=1, device="cpu", system_kwargs=system_kwargs)

        kwargs = self._system_kwargs(mock_get_mlp)
        assert kwargs["charge"] == 2
        assert kwargs["device"] == "cuda:1"
        # the caller's dict is not changed
        assert system_kwargs == {"charge": 2, "device": "cuda:1"}

    def test_ase_neutral_has_no_charge(self, mock_get_mlp):
        self._call(name="ase", charge=0)
        assert "charge" not in self._system_kwargs(mock_get_mlp)

    def test_ase_charged_warns(self, mock_get_mlp):
        with pytest.warns(UserWarning, match="mlp_system_kwargs"):
            self._call(name="ase", charge=-1)
        assert "charge" not in self._system_kwargs(mock_get_mlp)
