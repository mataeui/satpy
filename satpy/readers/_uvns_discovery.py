"""Variable record discovery and dataset metadata methods for the UVNS file handler (split from uvns.py)."""

from __future__ import annotations

import logging
from typing import Any, Mapping

import numpy as np

from satpy.readers._uvns_metadata import SYNTHETIC_DIMENSION_PREFIXES, DatasetNameRegistry, VariableRecord

logger = logging.getLogger("satpy.readers.uvns")  # same logger name as uvns.py

class DiscoveryMixin:
    """Variable record discovery and dataset metadata methods, extracted from UVNSFileHandler in uvns.py."""

    _apply_ancillary_references: Any  # supplied by UVNSFileHandler
    _apply_coordinate_references: Any  # supplied by UVNSFileHandler
    _coordinate_resolver: Any  # supplied by UVNSFileHandler
    _get_indexed_variable_attrs: Any  # supplied by UVNSFileHandler
    _name_registry: Any  # supplied by UVNSFileHandler
    _records: Any  # supplied by UVNSFileHandler
    accessor: Any  # supplied by UVNSFileHandler
    file_content: Any  # supplied by UVNSFileHandler
    filetype_info: Any  # supplied by UVNSFileHandler

    def _variable_paths(self) -> tuple[str, ...]:
        """Return all variable paths from Satpy's structural index."""
        return tuple(
            sorted(
                key
                for key, value in self.file_content.items()
                if self.accessor.is_variable(value)
            )
        )

    @staticmethod
    def _parse_dtype(dtype):
        """Return *dtype* as a numpy dtype, or None when unparsable."""
        if dtype is None:
            return None

        try:
            return np.dtype(dtype)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _dtype_is_vlen(dtype) -> bool:
        """Return True when an indexed dtype represents VLEN storage.

        Object dtypes without structure are variable-length at the raw
        HDF5 level. Compound dtypes report kind ``"V"`` with named fields
        and are excluded. A false positive only forces an eager open; a
        false negative can crash the backend.
        """
        dt = DiscoveryMixin._parse_dtype(dtype)

        return dt is not None and dt.kind == "O" and dt.names is None

    @staticmethod
    def _dtype_is_compound(dtype) -> bool:
        """Return True when an indexed dtype represents compound storage.

        Compound (structured) dtypes report kind ``"V"`` with named
        fields. The h5netcdf stack reads them lazily through a
        flat-dtype view whose size must divide the compound item size,
        which raises ``ValueError`` at compute time — too late for the
        standard fallback in :meth:`_get_item` to catch. Such variables
        are therefore read eagerly through the netCDF4 fallback.
        """
        dt = DiscoveryMixin._parse_dtype(dtype)

        return dt is not None and dt.kind == "V" and dt.names is not None

    def _build_variable_records(self) -> dict[str, VariableRecord]:
        """Build structural records from Satpy's indexed file content."""
        records: dict[str, VariableRecord] = {}

        for raw_path in self._variable_paths():
            path = DatasetNameRegistry.normalise_path(raw_path)

            attrs = self._get_indexed_variable_attrs(raw_path)

            dimensions = tuple(self.file_content[raw_path + "/dimensions"])
            shape = tuple(self.file_content[raw_path + "/shape"])
            raw_dtype = self.file_content[raw_path + "/dtype"]
            dtype = str(raw_dtype)

            self._warn_for_synthetic_dimensions(
                path,
                dimensions,
            )

            is_vlen_string = self.file_content.get(
                raw_path + "/is_vlen_string",
                False,
            )

            if not is_vlen_string:
                # Belt-and-braces: derive the flag from the dtype that
                # was indexed at collection time. Object dtypes without
                # structure are VLEN-backed at the raw HDF5 level.
                is_vlen_string = self._dtype_is_vlen(
                    self.file_content.get(raw_path + "/dtype"),
                )

            records[path] = VariableRecord(
                path=path,
                name=path.rsplit("/", 1)[-1],
                dataset_name="",
                dimensions=dimensions,
                shape=shape,
                dtype=dtype,
                is_vlen_string=is_vlen_string,
                is_compound=self._dtype_is_compound(raw_dtype),
                attrs=attrs,
            )

        return records

    def _assign_dataset_names(
        self,
        records: Mapping[str, VariableRecord],
    ) -> dict[str, VariableRecord]:
        """Add unique Satpy names to structural variable records."""
        return {
            path: VariableRecord(
                path=record.path,
                name=record.name,
                dataset_name=self._name_registry.dataset_name(path),
                dimensions=record.dimensions,
                shape=record.shape,
                dtype=record.dtype,
                is_vlen_string=record.is_vlen_string,
                is_compound=record.is_compound,
                attrs=record.attrs,
            )
            for path, record in records.items()
        }

    @staticmethod
    def _warn_for_synthetic_dimensions(
        path: str,
        dimensions: tuple[str, ...],
    ) -> None:
        """Warn when a backend-created synthetic dimension is present."""
        synthetic = [
            dimension
            for dimension in dimensions
            if str(dimension).startswith(SYNTHETIC_DIMENSION_PREFIXES)
        ]

        if synthetic:
            logger.warning(
                "Variable %r uses synthetic dimensions %r; no semantic "
                "dimension inference is performed by the normal UVNS path",
                path,
                synthetic,
            )

    def _build_dataset_infos(self) -> dict[str, dict[str, Any]]:
        """Build and cache Satpy dataset descriptions."""
        return {
            record.dataset_name: self._build_dataset_info(record)
            for record in self._records.values()
        }

    def _build_dataset_info(self, record) -> dict[str, Any]:
        """Build the Satpy dataset description for one variable record."""
        ds_info = dict(record.attrs)

        # Preserve the source attribute for diagnostics, but don't pass its
        # internal NetCDF paths directly to Satpy.
        raw_coordinates = ds_info.pop("coordinates", None)

        # Ancillary references are internal NetCDF paths; translate them to
        # Satpy dataset names so yaml_reader can resolve them at load time.
        raw_ancillary = ds_info.pop("ancillary_variables", None)

        ds_info.update(
            {
                "name": record.dataset_name,
                "file_key": record.path,
                "file_type": self.filetype_info["file_type"],
                "source_dimensions": record.dimensions,
                "source_shape": record.shape,
            }
        )

        if raw_coordinates is not None:
            ds_info["source_coordinates"] = raw_coordinates

        geographic_role = self._coordinate_resolver.geographic_role(
            record.attrs,
        )

        if geographic_role is not None:
            # yaml_reader's coordinate fallback identifies lon/lat
            # exclusively via standard_name.
            ds_info.setdefault("standard_name", geographic_role)
        else:
            self._apply_coordinate_references(ds_info, record)

        if raw_ancillary is not None:
            self._apply_ancillary_references(
                ds_info,
                record,
                raw_ancillary,
            )

        return ds_info

    def _configured_datasets(self, configured_datasets, handled_paths):
        """Merge configured datasets with the dynamic record index."""
        for is_available, configured_info in configured_datasets or []:
            ds_info = configured_info.copy()
            normalised_file_key = self._configured_file_key(ds_info)

            if not self._handles_configured_dataset(
                ds_info,
                normalised_file_key,
            ):
                yield is_available, ds_info
                continue

            handled_paths.add(normalised_file_key)
            dynamic_name = self._name_registry.dataset_name(normalised_file_key)
            merged_info = self._dataset_infos[dynamic_name].copy()
            merged_info.update(ds_info)
            merged_info["file_key"] = normalised_file_key
            yield True, merged_info

    def _configured_file_key(self, ds_info):
        """Return the normalised variable path a configured dataset targets."""
        file_key = ds_info.get("file_key", ds_info.get("name"))
        if file_key is None:
            return None
        return DatasetNameRegistry.normalise_path(file_key)

    def _handles_configured_dataset(self, ds_info, normalised_file_key):
        """Return whether this handler serves the configured dataset."""
        if normalised_file_key not in self._records:
            return False
        return bool(self.file_type_matches(ds_info["file_type"]))
