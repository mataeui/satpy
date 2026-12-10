"""Dimension normalisation and wavelength dispatch methods for the UVNS file handler (split from uvns.py)."""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any, Mapping

import xarray as xr

from satpy.readers._uvns_metadata import DIMENSION_RENAMES, AttributeNormalizer
from satpy.readers._uvns_wavelength import Sentinel4WavelengthHandler, Sentinel5WavelengthHandler, WavelengthHandler

logger = logging.getLogger("satpy.readers.uvns")  # same logger name as uvns.py

class NormaliseMixin:
    """Dimension normalisation and wavelength dispatch methods, extracted from UVNSFileHandler in uvns.py."""

    file_content: Any  # supplied by UVNSFileHandler

    @staticmethod
    def _squeeze_leading_time_dimension(data):
        """Drop a leading size-1 time dimension if present.

        yaml_reader builds SwathDefinitions from (lons, lats) pairs and
        cannot handle a leading size-1 time dimension (TROPOMI-style
        (time, y, x) coordinates).
        """
        if not data.dims:
            return data

        if data.dims[0] != "time" or data.shape[0] != 1:
            return data

        return data.isel(time=0)

    def _get_indexed_variable_attrs(
        self,
        variable_path: str,
    ) -> dict[str, Any]:
        """Return attributes copied into Satpy's structural index."""
        attr_prefix = variable_path + "/attr/"

        raw_attrs = {
            key[len(attr_prefix) :]: value
            for key, value in self.file_content.items()
            if key.startswith(attr_prefix)
        }

        return AttributeNormalizer.normalise_attrs(raw_attrs)

    @staticmethod
    def _normalise_dimensions(data):
        """Rename dimensions to Satpy/xarray conventions."""
        data = NormaliseMixin._rename_known_dimensions(data)

        new_dims = NormaliseMixin._deduplicate_dimension_names(data.dims)
        if new_dims == tuple(data.dims):
            return data

        logger.debug(
            "Normalising duplicate dimensions %r -> %r",
            data.dims,
            new_dims,
        )
        return xr.DataArray(
            data=data.data,
            dims=new_dims,
            attrs=data.attrs,
            name=data.name,
        )

    @staticmethod
    def _rename_known_dimensions(data):
        """Apply the known mission-to-Satpy dimension renames."""
        rename_mapping = {
            old_name: new_name
            for old_name, new_name in DIMENSION_RENAMES.items()
            if old_name in data.dims
        }
        if not rename_mapping:
            return data
        return data.rename(rename_mapping)

    @staticmethod
    def _deduplicate_dimension_names(dims):
        """Return dimension names with deterministic suffixes for repeats."""
        counts = Counter(dims)
        duplicates = {
            dim for dim, count in counts.items() if count > 1
        }

        seen = Counter()
        new_dims = []
        for dim in dims:
            if dim not in duplicates:
                new_dims.append(dim)
                continue
            suffix = NormaliseMixin._duplicate_dimension_suffix(seen[dim])
            new_dims.append(f"{dim}_{suffix}")
            seen[dim] += 1
        return tuple(new_dims)

    @staticmethod
    def _duplicate_dimension_suffix(index):
        """Return the suffix used for the index-th repeated dimension."""
        if index < 3:
            return ("x", "y", "z")[index]
        return str(index)

    @staticmethod
    def _public_dataset_metadata(
        ds_info: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Return dataset metadata suitable for an xarray result."""
        internal_keys = {
            "file_key",
            "file_type",
            "source_dimensions",
            "source_shape",
            "source_coordinates",
        }

        return {
            key: value for key, value in ds_info.items() if key not in internal_keys
        }

    def _create_wavelength_handler(self):
        """Create the wavelength handler for the current product.

        Handler selection is based on discovered variable names rather than
        file-type configuration.

        Sentinel-4 products are identified by the presence of assigned or
        calibrated spectral-map datasets.

        Sentinel-5 products are identified by the presence of nominal or
        calibrated wavelength coefficient datasets.

        Products that do not expose recognised wavelength metadata use the
        base wavelength handler which provides no derived wavelength
        datasets.
        """
        record_names = {record.name for record in self._records.values()}

        #
        # Sentinel-4
        #
        if (
            "assigned_spectral_map" in record_names
            or "calibrated_spectral_map" in record_names
        ):
            logger.info("Using Sentinel4WavelengthHandler")

            return Sentinel4WavelengthHandler(self)

        #
        # Sentinel-5
        #
        if (
            "nominal_wavelength_coefficients" in record_names
            or "calibrated_wavelength_coefficients" in record_names
        ):
            logger.info("Using Sentinel5WavelengthHandler")

            return Sentinel5WavelengthHandler(self)

        #
        # No wavelength support
        #
        logger.info("No wavelength handler selected")

        return WavelengthHandler(self)
