#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch inference (two-step in, one-step out) with AIFS conditioning:

- Seeds (t2 and t1=t2-6h) are read from RAW_DIR (.nc, var=my_output)
- AIFS forecast fields are used as the 13-channel large-scale conditioning (like ERA13),
  but ONLY for leads 6–120 h.
- If any needed AIFS lead time is missing, it will be filled by linear interpolation
  (or linear extrapolation at the ends) independently for each of the 13 variables.

Run window:
  START_T2_DATE → END_T2_DATE
  step = 6 h, rollout to +120 h

Output:
  ./inference_out/forecast_[YYYYmmddHH]_L0to120h.nc

NetCDF format (reference-style):
  - dims: step(21), lat(521), lon(721)
  - coords: step (hour since base_time), time (hours since base_time UTC), lat/lon (ascending)
  - vars: 25 named variables (step,lat,lon): 4*5 + 5 = 25
    Z/T/U/V/QV at p=[250,500,850,925] + T2/U10/V10/MSLP/DBZ
"""

import os
import re
import gc
import time as _time
from pathlib import Path
from typing import List, Tuple, Dict
from datetime import datetime, timedelta

import numpy as np
import torch
import xarray as xr
from netCDF4 import Dataset

# ───────────────── Fixed paths / device ─────────────────
RAW_DIR   = Path('/public/DataWarehouse/users/niuzeyi/region2/hires_test')   # seeds: t and t-6
PROC_DIR  = Path('/public/DataWarehouse/users/niuzeyi/regional/ainew/data/data')
AIFS_ROOT = Path('/public/DataWarehouse/users/niuzeyi/region2/aifs')        # cycle dirs: YYYYmmddHH
OUT_DIR   = Path('./inference_out')

TRAIN_OUT_DIR = Path('/public/DataWarehouse/users/niuzeyi/region2/ainew2/outmodel')
CKPT_CANDIDATES = [
    TRAIN_OUT_DIR / 'model_best_epoch0098.pth',
    TRAIN_OUT_DIR / 'model_best_epoch0098.pth',
]

DEVICE    = 'cuda:0'
USE_AMP   = True

# ───────────────── Run window / time step ─────────────────
START_T2_DATE = datetime(2025, 8, 8, 00)     # inclusive
END_T2_DATE   = datetime(2025, 11, 30, 00)   # inclusive

LEADS_HOURS = 120
STEP_HRS    = 6
assert LEADS_HOURS % STEP_HRS == 0
N_STEPS = LEADS_HOURS // STEP_HRS + 1     # 0,6,...,120 → 21

# ───────────────── Model params (must match training) ─────────────────
RESOLUTION      = (521, 721)
VARIABLE_NUMS   = 25
INPUT_LEN       = 2
PATCH_SIZE      = 1
DOWNSAMPLE_NUMS = 4
EMBED_DIM       = 768
STAGE_NUMS      = 48
NUM_HEADS       = 8
WINDOW_SIZE     = 7

ERA_VARIABLE_NUMS = 13     # AIFS->ERA13 style conditioning
ERA_TIME_STEPS    = 1

VAR_NAME  = 'my_output'
EPS = 1e-9

# Domain/grid (0.10°, ascending lat/lon in output)
LON_MIN, LON_MAX = 80.0, 152.0
LAT_MIN, LAT_MAX = 5.0,  57.0
HI_H, HI_W = RESOLUTION

# ───────────────── 25 output variable definitions (must match channel order) ─────────────────
P_MODEL = [250, 500, 850, 925]  # hPa
VAR_LIST = (
    [f"Z{p}"  for p in P_MODEL] +
    [f"T{p}"  for p in P_MODEL] +
    [f"U{p}"  for p in P_MODEL] +
    [f"V{p}"  for p in P_MODEL] +
    [f"QV{p}" for p in P_MODEL] +
    ["T2", "U10", "V10", "MSLP", "DBZ"]
)
assert len(VAR_LIST) == VARIABLE_NUMS, f"VAR_LIST must be 25, got {len(VAR_LIST)}"

VAR_ATTRS = {}
for p in P_MODEL:
    VAR_ATTRS[f"Z{p}"]  = dict(long_name=f"geopotential height at {p} hPa", units="m")
    VAR_ATTRS[f"T{p}"]  = dict(long_name=f"temperature at {p} hPa", units="K")
    VAR_ATTRS[f"U{p}"]  = dict(long_name=f"U wind at {p} hPa", units="m s-1")
    VAR_ATTRS[f"V{p}"]  = dict(long_name=f"V wind at {p} hPa", units="m s-1")
    VAR_ATTRS[f"QV{p}"] = dict(long_name=f"water vapor mixing ratio at {p} hPa", units="kg kg-1")
VAR_ATTRS["T2"]   = dict(long_name="2 m temperature", units="K")
VAR_ATTRS["U10"]  = dict(long_name="10 m U wind", units="m s-1")
VAR_ATTRS["V10"]  = dict(long_name="10 m V wind", units="m s-1")
VAR_ATTRS["MSLP"] = dict(long_name="mean sea-level pressure", units="hPa")
VAR_ATTRS["DBZ"]  = dict(long_name="maximum reflectivity", units="dBZ")

# ───────────────── AIFS(=ERA13) normalization stats (fixed) ─────────────────
ERA_MEAN = torch.tensor([
    56154.0895, 14560.2265, 260.6735, 283.8576, 7.7783, 1.1196,
    -0.4206, 0.0505, 288.1444, -0.2488, -0.1528, 1013.7572, 28.2979
], dtype=torch.float32).reshape(13, 1, 1)

ERA_STD  = torch.tensor([
    1986.3428, 574.5646, 10.8609, 11.6729, 11.7720, 6.3218,
    7.0000, 4.8497, 15.1439, 3.9757, 3.5948, 8.5594, 21.0976
], dtype=torch.float32).reshape(13, 1, 1)

FILL_MASK = 1e19

# ───────────────── Time parsing for seed .nc ─────────────────
_TIME_PATTERNS = [
    re.compile(r'(\d{4})[-_]?(\d{2})[-_]?(\d{2})[_-]?(\d{2})(\d{2})?'),
    re.compile(r'(\d{4})-(\d{2})-(\d{2})[_-](\d{2})[_-](\d{2})[_-](\d{2})'),
]

def parse_time_from_name(name: str) -> datetime:
    for pat in _TIME_PATTERNS:
        m = pat.search(name)
        if m:
            g = m.groups()
            if len(g) >= 6 and g[5] is not None:
                y, M, d, h, mi, s = map(int, g[:6])
                return datetime(y, M, d, h, mi, s)
            elif len(g) >= 5 and g[4] is not None:
                y, M, d, h, mi = map(int, g[:5])
                return datetime(y, M, d, h, mi)
            else:
                y, M, d, h = map(int, g[:4])
                return datetime(y, M, d, h)
    raise ValueError(f"Cannot parse time from filename: {name}")

def get_time_of_file(path: Path) -> datetime:
    try:
        with Dataset(str(path), 'r', mmap=False) as ds:
            if 'initial_time' in ds.ncattrs():
                s = ds.getncattr('initial_time')
                return datetime.strptime(s, "%m/%d/%Y (%H:%M)")
    except Exception:
        pass
    return parse_time_from_name(path.name)

def collect_sorted_pairs(raw_dir: Path) -> List[Tuple[Path, datetime]]:
    candidates = sorted(raw_dir.glob("*.nc"))
    pairs = []
    for p in candidates:
        try:
            t = get_time_of_file(p)
            pairs.append((p, t))
        except Exception as e:
            print(f"[WARN] skip no-time: {p.name} -> {e}")
    pairs.sort(key=lambda x: x[1])
    if not pairs:
        raise RuntimeError(f"No parsable .nc files in {raw_dir}")
    return pairs

def safe_read_nc(path: Path, var: str = VAR_NAME, retry=3, sleep=0.1) -> np.ndarray:
    last = None
    for _ in range(retry):
        try:
            with Dataset(str(path), 'r', mmap=False) as ds:
                if var not in ds.variables:
                    raise KeyError(f"{path.name} missing var '{var}'")
                arr = ds.variables[var][...]
            return np.array(arr, dtype=np.float32, copy=True)  # [C,H,W]
        except Exception as e:
            last = e
            _time.sleep(sleep)
    raise RuntimeError(f"read fail {path}: {last}")

def load_mean_std(proc_dir: Path):
    mean = np.load(proc_dir / 'mean.npz')['data'].astype(np.float32)
    std  = np.load(proc_dir / 'std.npz')['data'].astype(np.float32)
    return torch.from_numpy(mean), torch.from_numpy(std)

def pick_ckpt() -> Path:
    for p in CKPT_CANDIDATES:
        if p.exists():
            return p
    cands = sorted(TRAIN_OUT_DIR.glob("*.pth"))
    if cands:
        return cands[-1]
    raise FileNotFoundError(f"No checkpoint found in {TRAIN_OUT_DIR}. Tried: {CKPT_CANDIDATES}")

# ───────────────── AIFS: filename -> (base_dt, lead_h) ─────────────────
AIFS_NAME_RE = re.compile(
    r"shtm_(?P<base>\d{14})-(?P<lead>\d+)h-.*\.grib2$",
    re.IGNORECASE
)

def parse_aifs_from_filename(fp: Path):
    m = AIFS_NAME_RE.search(fp.name)
    if not m:
        return None, None
    base_dt = datetime.strptime(m.group("base"), "%Y%m%d%H%M%S")
    lead_h  = int(m.group("lead"))
    return base_dt, lead_h

def build_aifs_index(cycle_dir: Path, t2: datetime) -> Dict[int, Path]:
    """
    cycle_dir: /.../aifs/YYYYmmddHH
    files: shtm_YYYYmmddHH0000-24h-oper-fc.grib2
    return: lead_h -> file path (only for base_dt == t2 and lead>=0)
    """
    idx = {}
    base14 = t2.strftime("%Y%m%d%H") + "0000"
    t2_base = datetime.strptime(base14, "%Y%m%d%H%M%S")

    for fp in sorted(cycle_dir.glob("*.grib2")):
        base_dt, lead_h = parse_aifs_from_filename(fp)
        if lead_h is None:
            continue
        if base_dt != t2_base:
            continue
        if lead_h not in idx:
            idx[lead_h] = fp

    return idx

# ───────────────── AIFS GRIB2 -> 13ch on target 0.10° grid ─────────────────
def _get_latlon_names(da: xr.DataArray):
    lat_name = "latitude" if "latitude" in da.coords else ("lat" if "lat" in da.coords else None)
    lon_name = "longitude" if "longitude" in da.coords else ("lon" if "lon" in da.coords else None)
    if lat_name is None or lon_name is None:
        raise KeyError("Cannot find latitude/longitude coords in DataArray")
    return lat_name, lon_name

def _crop_and_regrid(da: xr.DataArray, lat_tgt: np.ndarray, lon_tgt: np.ndarray) -> xr.DataArray:
    lat_name, lon_name = _get_latlon_names(da)

    # crop first (handle lat direction)
    lat_vals = da[lat_name].values
    if lat_vals[0] > lat_vals[-1]:
        da = da.sel({lat_name: slice(LAT_MAX, LAT_MIN), lon_name: slice(LON_MIN, LON_MAX)})
        da = da.sortby(lat_name)  # ascending
    else:
        da = da.sel({lat_name: slice(LAT_MIN, LAT_MAX), lon_name: slice(LON_MIN, LON_MAX)})

    # regrid to target 0.10° grid
    da = da.interp({lat_name: lat_tgt, lon_name: lon_tgt}, method="linear")

    return da

def era_var_aifs(grib_path: Path, filter_keys: dict, prefer_name: str = None, scale: float = 1.0,
                lat_tgt: np.ndarray = None, lon_tgt: np.ndarray = None) -> np.ndarray:
    """
    Read one variable from AIFS GRIB2 via cfgrib, crop+regrid to target grid (521x721).
    """
    if lat_tgt is None or lon_tgt is None:
        raise ValueError("lat_tgt/lon_tgt must be provided")

    ds = xr.open_dataset(
        grib_path,
        engine="cfgrib",
        filter_by_keys=filter_keys,
        backend_kwargs={"indexpath": ""},  # avoid writing *.idx in shared fs
    )
    try:
        varname = prefer_name if (prefer_name and prefer_name in ds.data_vars) else list(ds.data_vars)[0]
        da = ds[varname]
        da = _crop_and_regrid(da, lat_tgt, lon_tgt)
        out = (da.values.astype(np.float32) * scale)
        out[out > FILL_MASK] = np.nan
        return out
    finally:
        try:
            ds.close()
        except Exception:
            pass

def read_aifs13(grib_path: Path, lat_tgt: np.ndarray, lon_tgt: np.ndarray) -> np.ndarray:
    """
    Build 13-ch "ERA-like" stack from one AIFS GRIB2 file on target grid:
    [z500,z850,t500,t850,u500,u850,v500,v850,t2m,u10,v10,mslp,tcw]
    shape: (13, H, W)
    """
    z500 = era_var_aifs(grib_path, {"typeOfLevel":"isobaricInhPa","level":500,"shortName":"z"}, "z",
                        lat_tgt=lat_tgt, lon_tgt=lon_tgt)
    z850 = era_var_aifs(grib_path, {"typeOfLevel":"isobaricInhPa","level":850,"shortName":"z"}, "z",
                        lat_tgt=lat_tgt, lon_tgt=lon_tgt)
    t500 = era_var_aifs(grib_path, {"typeOfLevel":"isobaricInhPa","level":500,"shortName":"t"}, "t",
                        lat_tgt=lat_tgt, lon_tgt=lon_tgt)
    t850 = era_var_aifs(grib_path, {"typeOfLevel":"isobaricInhPa","level":850,"shortName":"t"}, "t",
                        lat_tgt=lat_tgt, lon_tgt=lon_tgt)
    u500 = era_var_aifs(grib_path, {"typeOfLevel":"isobaricInhPa","level":500,"shortName":"u"}, "u",
                        lat_tgt=lat_tgt, lon_tgt=lon_tgt)
    u850 = era_var_aifs(grib_path, {"typeOfLevel":"isobaricInhPa","level":850,"shortName":"u"}, "u",
                        lat_tgt=lat_tgt, lon_tgt=lon_tgt)
    v500 = era_var_aifs(grib_path, {"typeOfLevel":"isobaricInhPa","level":500,"shortName":"v"}, "v",
                        lat_tgt=lat_tgt, lon_tgt=lon_tgt)
    v850 = era_var_aifs(grib_path, {"typeOfLevel":"isobaricInhPa","level":850,"shortName":"v"}, "v",
                        lat_tgt=lat_tgt, lon_tgt=lon_tgt)

    # near-sfc in AIFS example uses heightAboveGround(2/10)
    t2m  = era_var_aifs(grib_path, {"typeOfLevel":"heightAboveGround","level":2, "shortName":"2t"}, "t2m",
                        lat_tgt=lat_tgt, lon_tgt=lon_tgt)
    u10  = era_var_aifs(grib_path, {"typeOfLevel":"heightAboveGround","level":10,"shortName":"10u"}, "u10",
                        lat_tgt=lat_tgt, lon_tgt=lon_tgt)
    v10  = era_var_aifs(grib_path, {"typeOfLevel":"heightAboveGround","level":10,"shortName":"10v"}, "v10",
                        lat_tgt=lat_tgt, lon_tgt=lon_tgt)

    mslp = era_var_aifs(grib_path, {"typeOfLevel":"meanSea","shortName":"msl"}, "msl", scale=1/100.0,
                        lat_tgt=lat_tgt, lon_tgt=lon_tgt)

    # tcw / tcwv fallback
    try:
        tcw = era_var_aifs(grib_path, {"typeOfLevel":"entireAtmosphere","shortName":"tcw"}, "tcw",
                           lat_tgt=lat_tgt, lon_tgt=lon_tgt)
    except Exception:
        tcw = era_var_aifs(grib_path, {"typeOfLevel":"entireAtmosphere","shortName":"tcwv"}, "tcwv",
                           lat_tgt=lat_tgt, lon_tgt=lon_tgt)

    stack = np.stack([z500,z850,t500,t850,u500,u850,v500,v850,t2m,u10,v10,mslp,tcw], axis=0).astype(np.float32)
    return stack

# ───────────────── Fill missing AIFS leads (linear interp/extrap) ─────────────────
def fill_missing_leads(lead_to_arr: Dict[int, np.ndarray], needed_leads: List[int]) -> Dict[int, np.ndarray]:
    """
    lead_to_arr: available lead_h -> arr (13,H,W)
    needed_leads: leads to ensure exist (e.g., [6,12,...,120])

    Strategy:
      - If missing and there are neighbors (l<u): linear interpolation.
      - If missing at beginning/end: linear extrapolation using nearest two leads.
      - If only one lead exists: copy it.
    """
    if not lead_to_arr:
        return lead_to_arr

    # ensure float32
    for k in list(lead_to_arr.keys()):
        lead_to_arr[k] = lead_to_arr[k].astype(np.float32, copy=False)

    needed_leads = sorted(set(int(x) for x in needed_leads))

    def _sorted_avail():
        return sorted(lead_to_arr.keys())

    for h in needed_leads:
        if h in lead_to_arr:
            continue

        avail = _sorted_avail()
        if len(avail) == 1:
            lead_to_arr[h] = lead_to_arr[avail[0]].copy()
            continue

        lowers = [a for a in avail if a < h]
        uppers = [a for a in avail if a > h]

        if lowers and uppers:
            l = max(lowers)
            u = min(uppers)
            wl = (u - h) / float(u - l)
            wu = (h - l) / float(u - l)
            lead_to_arr[h] = (wl * lead_to_arr[l] + wu * lead_to_arr[u]).astype(np.float32)
        elif not lowers:
            # extrapolate below first using first two
            a0, a1 = avail[0], avail[1]
            slope = (lead_to_arr[a1] - lead_to_arr[a0]) / float(a1 - a0)
            lead_to_arr[h] = (lead_to_arr[a0] + (h - a0) * slope).astype(np.float32)
        else:
            # not uppers: extrapolate above last using last two
            a0, a1 = avail[-2], avail[-1]
            slope = (lead_to_arr[a1] - lead_to_arr[a0]) / float(a1 - a0)
            lead_to_arr[h] = (lead_to_arr[a1] + (h - a1) * slope).astype(np.float32)

    return lead_to_arr

# ───────────────── Main ─────────────────
def main():
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    torch.set_grad_enabled(False)
    torch.backends.cudnn.benchmark = True
    dev = torch.device(DEVICE)
    use_amp = (dev.type == "cuda") and USE_AMP

    # output grid (ascending)
    lat_vec = np.linspace(LAT_MIN, LAT_MAX, HI_H, dtype=np.float32)
    lon_vec = np.linspace(LON_MIN, LON_MAX, HI_W, dtype=np.float32)

    # mean/std for 25ch output normalization
    mean, std = load_mean_std(PROC_DIR)
    mean = mean.to(dev)
    std  = std.to(dev)

    # build model (with ERA/AIFS branch)
    from model import Model
    model = Model(
        resolution=RESOLUTION,
        variable_nums=VARIABLE_NUMS,
        input_time_steps=INPUT_LEN,
        patch_size=PATCH_SIZE,
        down_sample_nums=DOWNSAMPLE_NUMS,
        embed_dim=EMBED_DIM,
        stage_nums=STAGE_NUMS,
        num_heads=NUM_HEADS,
        window_size=WINDOW_SIZE,
        ERA_variable_nums=ERA_VARIABLE_NUMS,
        ERA_time_steps=ERA_TIME_STEPS,
    ).to(dev)

    # load checkpoint
    ckpt_path = pick_ckpt()
    ckpt = torch.load(ckpt_path, map_location='cpu')
    state = ckpt.get('state_dict', ckpt)
    model.load_state_dict(state, strict=True)
    model.eval()
    print(f"[CKPT] Loaded: {ckpt_path}")

    # collect seed files
    pairs = collect_sorted_pairs(RAW_DIR)

    def find_index(dt0: datetime) -> int:
        for idx, (_, tt) in enumerate(pairs):
            if tt == dt0:
                return idx
        return -1

    # build t2 list (every 00/12? here keep your original cadence; you can change it)
    t2_list = []
    cur = START_T2_DATE
    while cur <= END_T2_DATE:
        t2_list.append(cur)
        cur += timedelta(hours=12)  # daily 00UTC; change to timedelta(hours=12) if needed

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    step_td = timedelta(hours=STEP_HRS)

    for t2 in t2_list:
        t1 = t2 - timedelta(hours=6)
        tag = t2.strftime("%Y%m%d%H")
        nc_out = OUT_DIR / f"forecast_{tag}_L0to{LEADS_HOURS:02d}h.nc"

        print(f"\n[RUN] t2={t2}  t1={t1}  →  {nc_out.name}")

        i_t1 = find_index(t1)
        i_t2 = find_index(t2)
        if i_t1 < 0 or i_t2 < 0:
            print(f"[SKIP] Seeds not found in {RAW_DIR}: t1={t1}, t2={t2}")
            continue

        # seed read + normalize (25ch)
        s_t1 = torch.from_numpy(safe_read_nc(pairs[i_t1][0], VAR_NAME)).to(dev)  # [C,H,W]
        s_t2 = torch.from_numpy(safe_read_nc(pairs[i_t2][0], VAR_NAME)).to(dev)
        s_t1 = (s_t1 - mean) / (std + EPS)
        s_t2 = (s_t2 - mean) / (std + EPS)
        cur2 = torch.stack([s_t1, s_t2], dim=0).unsqueeze(0)  # [1,2,C,H,W]

        # AIFS cycle dir + build lead index
        aifs_cycle_dir = AIFS_ROOT / t2.strftime("%Y%m%d%H")
        aifs_idx = build_aifs_index(aifs_cycle_dir, t2)

        needed_leads = [k * STEP_HRS for k in range(1, N_STEPS)]  # 6..120 (NO 0)
        avail_needed = sorted([h for h in needed_leads if h in aifs_idx])

        if not avail_needed:
            print(f"[SKIP] No AIFS leads found under {aifs_cycle_dir} for {tag}. Need at least one in 6..120h.")
            del s_t1, s_t2, cur2
            torch.cuda.empty_cache()
            gc.collect()
            continue

        # read available AIFS leads once
        lead_to_era = {}
        print(f"[AIFS] cycle={aifs_cycle_dir}  available_leads={avail_needed}")
        for h in avail_needed:
            fp = aifs_idx[h]
            try:
                lead_to_era[h] = read_aifs13(fp, lat_tgt=lat_vec, lon_tgt=lon_vec)  # (13,H,W)
            except Exception as e:
                print(f"[WARN] failed reading AIFS lead {h}h: {fp.name} -> {e}")

        if not lead_to_era:
            print(f"[SKIP] AIFS read failed for all available leads under {aifs_cycle_dir}")
            del s_t1, s_t2, cur2
            torch.cuda.empty_cache()
            gc.collect()
            continue

        # fill missing leads among 6..120
        before = sorted(lead_to_era.keys())
        lead_to_era = fill_missing_leads(lead_to_era, needed_leads)
        after = sorted(lead_to_era.keys())
        missing_after = [h for h in needed_leads if h not in lead_to_era]
        print(f"[AIFS] leads_loaded={before}")
        if missing_after:
            print(f"[WARN] still missing leads after fill: {missing_after}")
        else:
            filled = sorted(set(needed_leads) - set(before))
            if filled:
                print(f"[AIFS] leads_filled_by_interp_or_extrap={filled}")

        # step/time coords (reference-style)
        step_hours = np.array([k * STEP_HRS for k in range(N_STEPS)], dtype=np.int32)
        time_hours = step_hours.astype(np.float64)  # hours since base_time

        with Dataset(str(nc_out), "w") as dsout:
            # dims
            dsout.createDimension("step", N_STEPS)
            dsout.createDimension("lat", HI_H)
            dsout.createDimension("lon", HI_W)

            # coords
            v_step = dsout.createVariable("step", "i4", ("step",))
            v_step.long_name = "forecast lead time"
            v_step.units = "hour since base_time"
            v_step[:] = step_hours

            v_time = dsout.createVariable("time", "f8", ("step",))
            v_time.long_name = "valid time"
            v_time.units = f"hours since {t2.strftime('%Y-%m-%d %H:%M:%S')} UTC"
            v_time.calendar = "gregorian"
            v_time[:] = time_hours

            v_lat = dsout.createVariable("lat", "f4", ("lat",))
            v_lon = dsout.createVariable("lon", "f4", ("lon",))
            v_lat.long_name = "latitude"
            v_lon.long_name = "longitude"
            v_lat.units = "degrees_north"
            v_lon.units = "degrees_east"
            v_lat[:] = lat_vec
            v_lon[:] = lon_vec

            # global attrs
            dsout.setncattr("title", "ISTM outputs (25 vars): 4 pressure levels × 5 vars + 5 surface vars")
            dsout.setncattr("description", "two-step-in (t1,t2), one-step-out rollout; AIFS conditioning (13ch) for leads 6-120h")
            dsout.setncattr("created_utc", f"{datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC")
            dsout.setncattr("model_ckpt", str(ckpt_path))
            dsout.setncattr("input_seed_times", f"{t1.isoformat()} , {t2.isoformat()}")
            dsout.setncattr("base_time_utc", t2.strftime("%Y-%m-%d %H:%M:%S"))
            dsout.setncattr("grid", "0.10° regular lat-lon (lat ascending, lon ascending)")
            dsout.setncattr("domain", f"lat[{LAT_MIN},{LAT_MAX}], lon[{LON_MIN},{LON_MAX}]")
            dsout.setncattr("var_list", ",".join(VAR_LIST))
            dsout.setncattr("aifs_cycle_dir", str(aifs_cycle_dir))
            dsout.setncattr("aifs_leads_used", "6-120h (missing filled by linear interp/extrap per-variable)")
            dsout.setncattr("aifs_leads_loaded", ",".join(str(x) for x in sorted(before)))

            # 25 vars
            v_map = {}
            for name in VAR_LIST:
                v = dsout.createVariable(
                    name, "f4", ("step", "lat", "lon"),
                    zlib=True, complevel=1, chunksizes=(1, HI_H, HI_W)
                )
                if name in VAR_ATTRS:
                    for kk, val in VAR_ATTRS[name].items():
                        v.setncattr(kk, val)
                v_map[name] = v

            # step=0: write current state (t2 denorm)
            s2_denorm = (s_t2 * (std + EPS) + mean)  # [C,H,W]
            arr0 = s2_denorm.detach().cpu().numpy().astype(np.float32)  # [C,H,W]
            for ci, vname in enumerate(VAR_LIST):
                v_map[vname][0, :, :] = arr0[ci, :, :]

            # rollout for k=1..20 (lead 6..120): use AIFS13
            last_out = None
            for k in range(1, N_STEPS):
                lead_h = int(k * STEP_HRS)

                if lead_h not in lead_to_era:
                    # should not happen if fill succeeded; fallback: use nearest available
                    avail = sorted(lead_to_era.keys())
                    nearest = min(avail, key=lambda x: abs(x - lead_h))
                    era_np = lead_to_era[nearest]
                else:
                    era_np = lead_to_era[lead_h]

                era13 = torch.from_numpy(era_np).to(dev)  # [13,H,W]
                era13 = (era13 - ERA_MEAN.to(dev)) / (ERA_STD.to(dev) + 1e-8)
                era13 = era13.unsqueeze(0).unsqueeze(1)   # [1,1,13,H,W]

                with torch.amp.autocast('cuda', enabled=use_amp):
                    out = model(cur2, era13)  # [1,25,H,W]
                last_out = out

                out_denorm = (out.squeeze(0) * (std + EPS) + mean)  # [25,H,W]
                arr = out_denorm.detach().cpu().numpy().astype(np.float32)

                for ci, vname in enumerate(VAR_LIST):
                    v_map[vname][k, :, :] = arr[ci, :, :]

                # rolling window in normalized space
                cur2 = torch.cat((cur2[:, 1:, ...], out.unsqueeze(1)), dim=1)

        print(f"[OK] Saved: {nc_out}")

        # cleanup
        try:
            del s_t1, s_t2, cur2, last_out
        except Exception:
            pass
        torch.cuda.empty_cache()
        gc.collect()

    print("\n[ALL DONE] Batch inference completed.")

if __name__ == "__main__":
    main()
