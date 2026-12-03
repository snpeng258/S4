"""Visible-bench collection window at 60°, without calling S4."""
from __future__ import annotations

from pathlib import Path

from config import load_config
from fim_study import full_observable_layout, mask_rows
from order_collection import active_orders_per_condition, collectible_orders_for_condition
from recipe import expand_measurement_conditions


def test_plus_one_window_at_60deg():
    cfg = load_config(Path(__file__).with_name("config_visible_p1500.yaml"))
    assert cfg.structure.grating_material == "Au"
    assert cfg.structure.substrate_material == "Si"
    assert cfg.optical.recipe.angles_deg == [60]
    by_az: dict[float, dict[float, list[int]]] = {}
    for cond in expand_measurement_conditions(cfg):
        orders = collectible_orders_for_condition(cond, cfg)
        by_az.setdefault(cond.azimuth_deg, {})[cond.wl_nm] = orders

    assert by_az[90][375] == [0, 1]
    assert by_az[90][405] == [0, 1]
    assert by_az[90][445] == [0, 1]
    assert by_az[82][375] == [0, 1]
    assert by_az[82][405] == [0]
    assert by_az[82][445] == [0]
    assert by_az[96][375] == [0]
    assert by_az[96][405] == [0]
    assert by_az[96][445] == [0, 1]
    assert -1 not in by_az[90][405]


def _layout_pairs(cfg, mask: str) -> set[tuple[float, int]]:
    masked = cfg.copy()
    masked.inverse.order_collection = "prop"
    masked.inverse.decoupling.enabled = False
    masked.optical.recipe.azimuths_deg = [float(a) for a in cfg.fim.azimuth_windows[mask]]
    pairs: set[tuple[float, int]] = set()
    for cond, orders in zip(expand_measurement_conditions(masked), active_orders_per_condition(masked)):
        for m in orders:
            pairs.add((float(cond.azimuth_deg), int(m)))
    return pairs


def _fim_pairs(cfg, mask: str) -> set[tuple[float, int]]:
    rows = full_observable_layout(cfg)
    sel = mask_rows(
        rows,
        mask,
        windows=cfg.fim.azimuth_windows,
        tol=cfg.fim.azimuth_tol_deg,
        keep_orders=cfg.fim.keep_orders,
    )
    return {
        (float(r.azimuth_deg), int(r.order_m))
        for r, keep in zip(rows, sel)
        if keep
    }


def test_density_masks_match_inverse_rows():
    cfg = load_config(Path(__file__).with_name("config_visible_p1500.yaml"))
    for mask in ("d1", "d2", "d5"):
        assert _layout_pairs(cfg, mask) == _fim_pairs(cfg, mask)
