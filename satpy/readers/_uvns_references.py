"""Coordinate and ancillary reference resolution methods for the UVNS file handler (split from uvns.py)."""

from __future__ import annotations

import logging

import numpy as np
import xarray as xr

from satpy.readers._uvns_metadata import resolve_variable_reference

logger = logging.getLogger("satpy.readers.uvns")  # same logger name as uvns.py

class ReferencesMixin:
    """Coordinate and ancillary reference resolution methods, extracted from UVNSFileHandler in uvns.py."""

    def _apply_coordinate_references(self, ds_info, record):
        """Attach resolved coordinate dataset names to a dataset info."""
        coordinates = self._coordinate_resolver.resolve(record)
        if coordinates:
            ds_info["coordinates"] = coordinates

    def _apply_ancillary_references(self, ds_info, record, raw_ancillary):
        """Translate NetCDF ancillary paths to Satpy dataset names.

        The NetCDF ``ancillary_variables`` attribute stores internal
        variable paths, but Satpy resolves ancillary datasets by dataset
        name when a dataset is loaded. References are resolved through
        the record index at discovery time, so unresolvable references
        are reported once per file instead of failing on every dataset
        load.
        """
        if isinstance(raw_ancillary, str):
            references = raw_ancillary.split()
        elif isinstance(raw_ancillary, (list, tuple, np.ndarray)):
            references = [str(ref) for ref in raw_ancillary]
        else:
            logger.warning(
                "Ignoring unsupported ancillary_variables type %s on %r",
                type(raw_ancillary).__name__,
                record.path,
            )
            return

        names = []
        for reference in references:
            ancillary_record, status = resolve_variable_reference(
                self._records,
                reference,
                record.path,
            )
            if ancillary_record is None and status == "missing":
                # Path resolution is scoped to the referring variable's
                # directory; a reference by name can point at a variable
                # stored in another group. Fall back to a unique match on
                # the variable's basename so valid ancillary links are
                # not dropped.
                ancillary_record = self._ancillary_record_by_basename(
                    reference,
                )

            if ancillary_record is None:
                # References to variables the file does not carry are a
                # known product quirk: the datasets load fine without
                # them, so this is only interesting when debugging a
                # file. Any other status - for example an ambiguous
                # reference this reader cannot resolve - stays a warning.
                log = logger.debug if status == "missing" else logger.warning
                log(
                    "Dataset %r references unresolvable ancillary variable "
                    "%r (%s)",
                    record.path,
                    reference,
                    status,
                )
                continue
            names.append(ancillary_record.dataset_name)

        if names:
            ds_info["ancillary_variables"] = names

    def _ancillary_record_by_basename(self, reference):
        """Return the record whose variable name matches ``reference``.

        Returns ``None`` unless exactly one record matches, so an
        ambiguous name never resolves to an arbitrary variable.
        """
        name = str(reference).rsplit("/", 1)[-1]
        matches = [
            rec
            for rec in self._records.values()
            if rec.path.rsplit("/", 1)[-1] == name
        ]
        return matches[0] if len(matches) == 1 else None

    def _broadcast_geographic_axis(self, key, data):
        """Broadcast a 1-D geographic axis onto its complementary grid.

        Regular grids store longitude along one dimension and latitude
        along another; satpy needs both coordinate arrays on the source
        variable's grid, so the 1-D axis is expanded to the shape of the
        2-D record that spans both axes.
        """
        if not isinstance(key, str) or not isinstance(data, xr.DataArray):
            return data
        records = getattr(self, "_records", None) or {}
        record = records.get(key)
        if record is None or len(record.dimensions) != 1:
            return data
        partner_name = {
            "longitude": "latitude",
            "latitude": "longitude",
        }.get(key.rsplit("/", 1)[-1])
        if partner_name is None:
            return data
        group, sep, _ = key.rpartition("/")
        partner_path = f"{group}/{partner_name}" if sep else partner_name
        target = self._grid_record_for_axes(records, record,
                                            records.get(partner_path))
        if target is None:
            return data
        return self._expand_axis_to_grid(data, record, target)

    @staticmethod
    def _grid_record_for_axes(records, record, partner):
        """Return the 2-D record spanning both axis dimensions, if any."""
        if partner is None or len(partner.dimensions) != 1:
            return None
        if partner.dimensions == record.dimensions:
            return None
        wanted = {partner.dimensions[0], record.dimensions[0]}
        return next(
            (candidate for candidate in records.values()
             if len(candidate.dimensions) == 2
             and set(candidate.dimensions) == wanted),
            None,
        )

    @staticmethod
    def _expand_axis_to_grid(data, record, target):
        """Reshape and broadcast a 1-D axis array onto the target grid."""
        axis_dim = record.dimensions[0]
        if axis_dim not in target.dimensions:
            return data
        if tuple(data.dims) == tuple(target.dimensions):
            return data
        if tuple(data.dims) != (axis_dim,):
            return data
        layout = [1] * len(target.dimensions)
        layout[target.dimensions.index(axis_dim)] = data.shape[0]
        arr = data.data.reshape(tuple(layout))
        try:
            import dask.array as da
        except ImportError:
            da = None
        if da is not None and isinstance(arr, da.Array):
            arr = da.broadcast_to(arr, tuple(target.shape))
        else:
            arr = np.broadcast_to(np.asanyarray(arr), tuple(target.shape))
        return xr.DataArray(
            data=arr,
            dims=target.dimensions,
            attrs=dict(data.attrs or {}),
            name=data.name,
        )
