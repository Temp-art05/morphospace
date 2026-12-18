"""Dữ liệu cho P13 (sinh thái creative): thị trường mô phỏng có đáp án, sinh bằng code, cache trong phiên."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from morphospace import config
from morphospace.ecology import density, model, simulate, space

N_BOOT = 40
SIGMA_GRID = 15


def cfg_mem() -> config.Config:
    return config.Config(
        root=Path("."), data_dir=Path("/nonexistent-eco"), models_cache=Path("/nonexistent-eco")
    )


@lru_cache(maxsize=32)
def sim(name: str = "base", seed: int = 0, **kw) -> simulate.SimMarket:
    return simulate.simulate(simulate.scenario(name, seed=seed, **kw))


def parts(m: simulate.SimMarket, *, ard: bool = False):
    n_emb = m.scenario.dim - m.scenario.axes_dims if ard else None
    pos = space.from_matrix(m.ids, m.X, n_emb=n_emb)
    units = model.build_units(m.units[["creative_id", "geo", "week", "impressions", "installs", "clicks"]])
    dens = density.DensityTable(m.own_density, m.comp_density, m.geos, m.weeks)
    return pos, units, dens


@lru_cache(maxsize=32)
def fitted(name: str = "base", seed: int = 0, n_boot: int = N_BOOT, ard: bool = False, **kw):
    m = sim(name, seed, **kw)
    pos, units, dens = parts(m, ard=ard)
    ef = model.fit(cfg_mem(), units, pos, dens, n_boot=n_boot, sigma_grid_n=SIGMA_GRID, ard=ard)
    return m, ef


def write(ms_root, con, name: str = "base", seed: int = 0, **kw):
    """Ghi thị trường mô phỏng vào kho tạm (`ms_root`); trả (sim, vdb, info)."""
    from morphospace.store import vectors

    vdb = vectors.connect(ms_root.vectors_dir)
    m = sim(name, seed, **kw)
    info = simulate.write_store(ms_root, con, vdb, m)
    return m, vdb, info
