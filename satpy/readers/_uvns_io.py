"""Variable access and fallbacks methods for the UVNS file handler (split from uvns.py)."""

from __future__ import annotations

import logging
import warnings

import netCDF4
import numpy as np
import xarray as xr

from satpy.readers._uvns_metadata import DatasetNameRegistry

logger = logging.getLogger("satpy.readers.uvns")  # same logger name as uvns.py

def _read_raw_attribute(filename, key, attr_name):
    """Read an attribute netCDF4 reports as an unsupported datatype.

    netCDF4 cannot decode compound (structured) attribute values; h5py can
    read them at the HDF5 level. Returns a coerced plain-Python value, or
    None when the attribute cannot be recovered.
    """
    try:
        import h5py
    except ImportError:
        return None
    parts = key.split("/")
    group = "/".join(parts[:-1])
    var_name = parts[-1]
    try:
        with h5py.File(filename, "r") as h5f:
            node = h5f[group] if group else h5f
            if var_name not in node:
                return None
            if attr_name not in node[var_name].attrs:
                return None
            raw = node[var_name].attrs[attr_name]
        return _coerce_attribute(raw)
    except Exception:
        return None

def _coerce_attribute(value):
    """Convert attribute values netCDF4 refuses to decode into plain Python.

    Compound (structured) attributes become dicts (scalar records) or lists
    of dicts (array records); bytes are decoded to str.
    """
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, str):
        return value
    if isinstance(value, np.ndarray):
        if value.dtype.names:
            if value.shape == ():
                return {name: _coerce_attribute(value[name]) for name in value.dtype.names}
            return [{name: _coerce_attribute(item[name]) for name in value.dtype.names}
                    for item in value]
        if value.dtype.kind in ("S", "O"):
            return [_coerce_attribute(item) for item in value.tolist()]
        return value.tolist()
    if isinstance(value, np.void) and value.dtype.names:
        return {name: _coerce_attribute(value[name]) for name in value.dtype.names}
    if isinstance(value, np.generic):
        item = value.item()
        return item.decode("utf-8", "replace") if isinstance(item, bytes) else item
    if isinstance(value, (list, tuple)):
        return [_coerce_attribute(item) for item in value]
    return value

class IOMixin:
    """Variable access and fallbacks methods, extracted from UVNSFileHandler in uvns.py."""

    def _get_item(self, key, always_cache):
        """Read an item, applying UVNS-specific fallbacks.

        The standard opener handles normal variables. Three UVNS-specific
        cases are handled here, in one place:

        1. Compound-dtype variables are read eagerly through the
           netCDF4 fallback. The h5netcdf stack applies a flat-dtype
           view at compute time that raises ``ValueError`` for
           structured dtypes, so the failure never surfaces during the
           lazy read where the standard fallback could catch it.
        2. Variables the xarray/h5netcdf stack cannot read during the
           standard open (malformed time/dimension metadata) fall back
           to a direct netCDF4 read.
        3. VLEN string variables are loaded eagerly — lazy dask access
           to HDF5 VLEN datasets can crash the h5py/h5netcdf stack.
        """
        record = self._uvns_record(key)

        if record is not None and (
            record.is_compound
            or len(set(record.dimensions)) != len(record.dimensions)
        ):
            if key in self.cached_variables:
                return self.cached_variables[key]
            logger.debug(
                "Reading compound-dtype variable via netCDF4 fallback: %s",
                key,
            )
            return self._netcdf4_fallback(key)

        try:
            val = super()._get_item(key, always_cache)
        except Exception:
            logger.debug(
                "Standard read failed for %s; trying netCDF4 fallback",
                key,
                exc_info=True,
            )
            return self._netcdf4_fallback(key)

        if self._requires_eager_load(record, val):
            logger.debug("Opening VLEN string variable eagerly: %s", key)
            val = val.load()
            self.cached_variables[key] = val

        return val

    def _open_root_store(self, *args, **kwargs):
        """Open the root store while muting netCDF4 compound noise.

        netCDF4 emits 'unsupported Compound type, skipping...' when it
        encounters structured attribute values it cannot decode;
        such values are recovered separately via the h5py fallback.
        """
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Duplicate dimension names present",
                category=UserWarning,
            )
            warnings.filterwarnings("ignore", message=".*unsupported Compound.*")
            return super()._open_root_store(*args, **kwargs)

    def _netcdf4_fallback(self, key):
        """Read *key* eagerly with netCDF4 and cache the result."""
        val = self._read_via_netcdf4(key)
        self.cached_variables[key] = val
        return val

    @staticmethod
    def _requires_eager_load(record, val):
        """Return whether a VLEN-backed value must be loaded eagerly.

        Lazy dask access to HDF5 VLEN datasets can crash the
        h5py/h5netcdf stack, so such values are read eagerly.
        """
        if record is None or not record.is_vlen_string:
            return False

        if not isinstance(val, xr.DataArray):
            return False

        return val.chunks is not None

    def _uvns_record(self, key):
        """Return the variable record for *key*, if discovery has run."""
        records = getattr(self, "_records", None)
        if not records:
            return None
        return records.get(DatasetNameRegistry.normalise_path(key))

    def _read_via_netcdf4(self, key):
        """Read a variable directly with netCDF4.

        Fallback for variables the xarray/h5netcdf stack cannot read.
        This is the repurposed implementation of the former
        ``read_compound_via_netcdf4`` and works for any variable, not
        only compounds.
        """
        parts = key.split("/")
        group = "/".join(parts[:-1]) or None
        name = parts[-1]

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Duplicate dimension names present",
                category=UserWarning,
            )
            warnings.filterwarnings("ignore", message=".*unsupported Compound.*")
            ds = netCDF4.Dataset(self.filename)
        try:
            grp = ds if group is None else ds[group]
            var = grp.variables[name]
            data = var[...]

            attrs = {}
            for attr_name in var.ncattrs():
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        value = var.getncattr(attr_name)
                    if any("unsupported Compound" in str(w.message) for w in caught):
                        raise KeyError("unsupported Compound attribute")
                    attrs[attr_name] = value
                except Exception:
                    raw = _read_raw_attribute(self.filename, key, attr_name)
                    if raw is not None:
                        attrs[attr_name] = raw
                    else:
                        logger.warning(
                            "Skipping unreadable attribute %r on %r",
                        attr_name,
                        key,
                    )

            logger.debug(
                "Loaded variable via netCDF4 fallback: %s (dtype=%s)",
                key,
                data.dtype,
            )
            return xr.DataArray(
                data=data,
                dims=self._deduplicate_dimension_names(var.dimensions),
                attrs=attrs,
                name=name,
            )
        finally:
            ds.close()
