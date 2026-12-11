"""Generic metadata-driven reader for UVNS-family products.

This module provides the first refactored implementation of the dynamic
Sentinel-4, Sentinel-5, and Sentinel-5P UVNS reader.

The file handler:

* uses Satpy's NetCDF4FileHandler and its existing structural index;
* exposes NetCDF/HDF5 variables dynamically;
* preserves full internal paths as the canonical variable identity;
* assigns deterministic, unique Satpy dataset names;
* translates explicit NetCDF ``coordinates`` attributes into Satpy coordinate
  dataset references;
* translates NetCDF ``ancillary_variables`` references into Satpy dataset
  names so ancillary datasets load with their parent dataset;
* normalises known byte-string attribute representations;
* performs no shape-based coordinate guessing.

Metadata index structures (records, name registry, coordinate resolution)
live in :mod:`satpy.readers._uvns_metadata`.

Legacy recovery logic is intentionally not included here. It should be added
later only for representative products that demonstrably require it.
"""

from __future__ import annotations

import logging
import warnings

from satpy.readers._uvns_discovery import DiscoveryMixin  # noqa: F401  (re-export for tests)
from satpy.readers._uvns_io import IOMixin, _coerce_attribute, _read_raw_attribute  # noqa: F401  (re-export for tests)
from satpy.readers._uvns_metadata import (  # noqa: F401  (re-export for tests)
    AttributeNormalizer,
    CoordinateResolver,
    DatasetNameRegistry,
    VariableRecord,
)
from satpy.readers._uvns_normalise import NormaliseMixin
from satpy.readers._uvns_references import ReferencesMixin
from satpy.readers._uvns_time import TimeMixin
from satpy.readers._uvns_wavelength import (  # noqa: F401  (re-export for tests)
    Sentinel4WavelengthHandler,
    Sentinel5WavelengthHandler,
    WavelengthHandler,
)
from satpy.readers.core.netcdf import NetCDF4FileHandler

logger = logging.getLogger(__name__)





class UVNSFileHandler(DiscoveryMixin, NormaliseMixin, ReferencesMixin, IOMixin, TimeMixin, NetCDF4FileHandler):
    """Dynamically discover and load UVNS-family file variables."""

    def read_variable(self, *args, **kwargs):
        """Read a variable with the reader's advisory notices muted."""
        with warnings.catch_warnings():
            self._mute_advisory_notices()
            return super().read_variable(*args, **kwargs)

    def _get_dataset(self, *args, **kwargs):
        """Open the dataset with the reader's advisory notices muted."""
        with warnings.catch_warnings():
            self._mute_advisory_notices()
            return super()._get_dataset(*args, **kwargs)

    def _mute_advisory_notices(self):
        """Register the reader-scoped advisory filters.

        The duplicate-dimension notice and xarray's chunk-alignment hint
        (the reader's fixed chunk size can split the product's stored
        chunks) are both informational: the data loads correctly either
        way. Only these exact messages are muted, so every other warning
        from the shared backend still propagates.
        """
        warnings.filterwarnings(
            "ignore",
            message="Duplicate dimension names present",
            category=UserWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message="The specified chunks separate the stored chunks",
        )

    def __init__(
        self,
        filename,
        filename_info,
        filetype_info,
        engine="h5netcdf",
    ):
        """Initialise the file handler and build the dynamic registry."""
        super().__init__(
            filename,
            filename_info,
            filetype_info,
            engine=engine,
        )

        logger.info(
            "Opening UVNS file: %s",
            filename,
        )


        self._records = self._build_variable_records()
        self._name_registry = DatasetNameRegistry(self._records)
        self._records = self._assign_dataset_names(self._records)

        self._coordinate_resolver = CoordinateResolver(
            self._records,
            self._name_registry,
        )
        self._dataset_infos = self._build_dataset_infos()

        self._wavelength_handler = self._create_wavelength_handler()

        self._derived_dataset_infos = self._wavelength_handler.discover()

        logger.info(
            "Discovered %s wavelength datasets",
            len(self._derived_dataset_infos),
        )

    # Inherited


    _GLOBAL_TIME_ATTRS = {
        "start": ("time_coverage_start", "start_time", "time_reference"),
        "end": ("time_coverage_end", "end_time"),
    }







    @property
    def sensor_names(self):
        """Return the sensors associated with this file."""
        sensor = self.filename_info.get(
            "sensor",
            self.filetype_info.get("sensor"),
        )

        if sensor is None:
            return set()

        if isinstance(sensor, str):
            return {sensor}

        return set(sensor)


















    def __getitem__(self, key):
        """Read keys via the base handler, muting the reader's advisory noise.

        Beyond the shared advisory filters, netCDF4 emits 'unsupported
        Compound type, skipping...' for structured attributes it cannot
        decode; such values are recovered separately via the h5py
        fallback.
        """
        with warnings.catch_warnings():
            self._mute_advisory_notices()
            warnings.filterwarnings("ignore", message=".*unsupported Compound.*")
            data = super().__getitem__(key)
        return self._broadcast_geographic_axis(key, data)







    def available_datasets(self, configured_datasets=None):
        """Report configured and dynamically discovered datasets."""
        handled_paths: set[str] = set()

        yield from self._configured_datasets(configured_datasets, handled_paths)

        for path, record in self._records.items():
            if path in handled_paths:
                continue
            yield True, self._dataset_infos[record.dataset_name].copy()

        for ds_info in self._derived_dataset_infos.values():
            yield True, ds_info.copy()




    def get_dataset(self, ds_id, ds_info):
        """Load and normalise a dataset by its identifier and metadata configuration.

        This method extracts the target dataset from the file handler,
        standardises its dimensions, cleans up metadata attributes, and
        applies the expected Satpy dataset name.
        """
        derived_type = ds_info.get("derived_type")
        if derived_type is not None:

            return self._wavelength_handler.get_dataset(ds_info)

        file_key = DatasetNameRegistry.normalise_path(
            ds_info.get("file_key", ds_id["name"])
        )

        logger.debug(
            "Loading dataset %s",
            ds_id["name"],
        )
        data = self[file_key]

        if data is None:
            raise RuntimeError(f"{file_key} returned None")

        data = self._normalise_dimensions(data)

        # The variable's own attributes still carry the raw NetCDF
        # ``ancillary_variables`` paths. Publish the names translated
        # against this file's records instead (empty when every
        # reference is unresolvable), so yaml_reader's load-time
        # resolution only ever sees Satpy dataset names.
        if "ancillary_variables" in ds_info or "ancillary_variables" in data.attrs:
            data.attrs["ancillary_variables"] = ds_info.get(
                "ancillary_variables", []
            )

        data = self._squeeze_leading_time_dimension(data)

        attrs = AttributeNormalizer.normalise_attrs(data.attrs)

        attrs.update(self._public_dataset_metadata(ds_info))

        data.attrs = attrs

        if data.name != ds_id["name"]:

            data = data.rename(ds_id["name"])

        return data



    def iter_dataset_infos(self):
        """Return cached discovery metadata."""
        yield from self._dataset_infos.items()







    #
    # Generic Metadata Repair Framework
    # ---------------------------------
    #
    # These repair paths address metadata and backend
    # interoperability issues observed across UVNS products.
    #
    # Existing repair paths:
    #
    # * CF time repair
    # * Dimension/scalar collision repair
    # * VLEN handling
    # * Compound dtype repair
    #
