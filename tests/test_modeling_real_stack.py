"""Smoke tests against the complete conda-forge DiffPy modeling stack."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("diffpy.structure")
pytest.importorskip("diffpy.srreal.pdfcalculator")
pytest.importorskip("diffpy.srfit.fitbase")
pytest.importorskip("diffpy.morph.morphpy")

from diffpy.pdfgui.modeling.morph_adapter import MorphConfig, compare_pdf_files
from diffpy.pdfgui.modeling.srfit_adapter import (
    SrFitRecipeConfig,
    build_single_phase_recipe,
    save_refined_profile,
)
from diffpy.pdfgui.modeling.srreal_adapter import (
    SrRealSimulationConfig,
    simulate_structure_pdf,
)

_CIF = """data_Ni
_space_group_name_H-M_alt 'P 1'
_cell_length_a 3.5200
_cell_length_b 3.5200
_cell_length_c 3.5200
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Ni1 Ni 0 0 0 1 0.005
"""


def test_real_srreal_srfit_and_morph_adapters(tmp_path: Path) -> None:
    structure_file = tmp_path / "nickel.cif"
    structure_file.write_text(_CIF, encoding="utf-8")
    simulated_file = tmp_path / "nickel.gr"

    simulation = simulate_structure_pdf(
        structure_file,
        simulated_file,
        SrRealSimulationConfig(
            mode="periodic",
            scattering_type="X",
            q_min=0.0,
            q_max=20.0,
            r_min=0.5,
            r_max=6.0,
            r_step=0.05,
            qdamp=0.02,
        ),
    )
    simulated = np.loadtxt(simulated_file)
    assert simulation.points == simulated.shape[0]
    assert simulated.shape[1] == 2
    assert np.all(np.isfinite(simulated))

    bundle = build_single_phase_recipe(
        structure_file,
        simulated_file,
        SrFitRecipeConfig(
            periodic=True,
            scattering_type="X",
            q_min=0.0,
            q_max=20.0,
            r_min=0.5,
            r_max=6.0,
            r_step=0.05,
            refine_lattice=False,
            refine_adp=False,
            refine_positions=False,
            initial_scale=1.0,
            initial_qdamp=0.02,
            initial_qbroad=0.0,
            initial_delta2=0.0,
        ),
    )
    values = np.asarray(bundle.recipe.getValues(), dtype=float)
    residual = np.asarray(bundle.recipe.residual(values), dtype=float)
    assert residual.ndim == 1
    assert residual.size > 10
    assert np.all(np.isfinite(residual))

    refined_file = tmp_path / "nickel-refined.dat"
    save_refined_profile(bundle, refined_file)
    refined = np.loadtxt(refined_file)
    assert refined.shape[1] == 5
    assert np.all(np.isfinite(refined[:, :4]))
    assert np.isnan(refined[:, 4]).all()

    morphed_file = tmp_path / "nickel-morphed.gr"
    morph_result = compare_pdf_files(
        simulated_file,
        simulated_file,
        output_file=morphed_file,
        config=MorphConfig(
            scale=1.0,
            stretch=0.0,
            smear_pdf=0.0,
            x_min=0.5,
            x_max=6.0,
            apply_only=True,
        ),
    )
    assert morph_result["points"] > 10
    assert np.loadtxt(morphed_file).shape[1] == 2
    json.dumps(morph_result, allow_nan=False)


@pytest.mark.parametrize("unit_sigma", [True, False])
def test_srfit_exports_explicit_uncertainties_on_selected_grid(tmp_path: Path, unit_sigma) -> None:
    structure = tmp_path / "nickel.cif"
    structure.write_text(_CIF, encoding="utf-8")
    observed = tmp_path / "observed.gr"
    r = np.arange(1, 6, 0.125)
    sigma = np.ones_like(r) if unit_sigma else 0.1 + 0.05 * r
    np.savetxt(observed, np.column_stack((r, np.sin(r), np.full_like(r, 0.01), sigma)))
    bundle = build_single_phase_recipe(
        structure,
        observed,
        SrFitRecipeConfig(
            r_min=2.0, r_max=4.0, r_step=0.25, q_max=20.0,
            refine_lattice=False, refine_adp=False,
        ),
    )
    bundle.recipe.residual(bundle.recipe.getValues())
    result = np.loadtxt(save_refined_profile(bundle, tmp_path / "refined.dat"))
    selected = np.arange(8, 25, 2)
    np.testing.assert_array_equal(result[:, 0], r[selected])
    np.testing.assert_allclose(result[:, 4], sigma[selected], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        ({}, ("N", 1.5, 16.0)),
        ({"scattering_type": "X", "q_min": 0.0, "q_max": 20.0}, ("X", 0.0, 20.0)),
        ({"q_max": 18.0}, ("N", 1.5, 18.0)),
    ],
)
def test_srfit_resolves_header_and_explicit_conditions(tmp_path, requested, expected):
    structure = tmp_path / "nickel.cif"
    structure.write_text(_CIF, encoding="utf-8")
    observed = tmp_path / "observed.gr"
    r = np.arange(0.5, 6, 0.05)
    np.savetxt(
        observed, np.column_stack((r, np.sin(r))),
        header="neutron PDFgetN\nqmin = 1.5\nqmax = 16.0",
    )
    original = observed.read_bytes()
    settings = SrFitRecipeConfig(
        r_min=0.5, r_max=5.95, r_step=0.05, refine_lattice=False, refine_adp=False,
        **requested,
    )
    bundle = build_single_phase_recipe(structure, observed, settings)
    bundle.recipe.residual(bundle.recipe.getValues())
    generator = bundle.recipe.pdf.G
    assert (generator.getScatteringType(), generator.getQmin(), generator.getQmax()) == expected
    if requested:
        assert any("overrides PDF header" in warning for warning in bundle.warnings)
    assert observed.read_bytes() == original


def test_srfit_rejects_incompatible_header_and_requested_q_bounds(tmp_path):
    structure = tmp_path / "nickel.cif"
    structure.write_text(_CIF, encoding="utf-8")
    data = tmp_path / "observed.gr"
    r = np.arange(0.5, 6, 0.05)
    np.savetxt(data, np.column_stack((r, np.sin(r))), header="qmin = 2.0\nqmax = 16.0")
    with pytest.raises(ValueError, match="q_max must be greater than q_min"):
        build_single_phase_recipe(structure, data, SrFitRecipeConfig(q_max=1.0))


@pytest.mark.parametrize("mode", ["periodic", "debye"])
def test_simulate_and_fit_preserve_scattering_and_periodicity(tmp_path: Path, mode: str):
    from diffpy.srreal.pdfcalculator import DebyePDFCalculator, PDFCalculator
    from diffpy.srreal.scatteringfactortable import ScatteringFactorTable
    from diffpy.srreal.structureadapter import nosymmetry
    from diffpy.structure import load_structure

    # Free-text header parsing can mistake a filename for the radiation type.
    structure = tmp_path / "xray-control.cif"
    structure.write_text(_CIF + "Al1 Al 0.5 0.5 0 1 0.005\n", encoding="utf-8")
    data = tmp_path / "generated.gr"
    qmax = 20.123456789
    simulate_structure_pdf(
        structure, data,
        SrRealSimulationConfig(
            mode=mode, scattering_type="N", q_min=0.0, q_max=qmax,
            r_min=0.5, r_max=6.0, r_step=0.05,
        ),
    )
    model = load_structure(str(structure))
    periodic = mode == "periodic"
    calculator = PDFCalculator if periodic else DebyePDFCalculator
    reference = calculator(qmin=0.0, qmax=qmax, rmin=0.5, rmax=6.0, rstep=0.05)
    reference.scatteringfactortable = ScatteringFactorTable.createByType("N")
    expected = reference(model if periodic else nosymmetry(model))
    np.testing.assert_allclose(np.loadtxt(data), np.column_stack(expected), rtol=1e-12, atol=1e-12)

    bundle = build_single_phase_recipe(
        structure, data,
        SrFitRecipeConfig(periodic=periodic, refine_lattice=False, refine_adp=False),
    )
    bundle.recipe.residual(bundle.recipe.getValues())
    generator = bundle.recipe.pdf.G
    assert generator.getScatteringType() == "N"
    assert generator.getQmax() == pytest.approx(qmax, rel=1e-12)
