# Surface Wetness Index

[![tests](https://github.com/hilawe/surface-wetness-index/actions/workflows/ci.yml/badge.svg)](https://github.com/hilawe/surface-wetness-index/actions/workflows/ci.yml)

The Surface Wetness Index is an empirical passive-microwave detector of land
surface wetness, snow cover, and inundation, originally developed by Alan Basist
and colleagues at the NOAA National Climatic Data Center between roughly 1998
and 2004 from the Defense Meteorological Satellite Program (DMSP) Special Sensor
Microwave/Imager (SSM/I) record. From the seven SSM/I imager channels the
algorithm classifies each grid cell by surface and atmospheric condition through
a 42-node decision tree and retrieves three quantities: a 0 to 100 wetness index
(WET), a near-surface temperature (RTEMP), and a snow and ice
flag derived from microwave scattering (SNOW). Through the 2000s the index was a
widely cited detector of surface wetness and inundation in the BAMS State of the
Climate reports and in agricultural and hydrological monitoring. Development at
NCDC stopped after Basist left the agency.

This repository reconstructs the algorithm on the modern SSM/I and Special Sensor
Microwave Imager/Sounder (SSMIS) record, on the Colorado State University (CSU)
Brightness Temperature Fundamental Climate Data Record, whose intercalibrated
input spans 1987 to the present under NOAA stewardship. That span is the input
record's, not yet a demonstrated product capability. The validated results so
far cover single months on SSMIS and SSM/I and a multiyear single-sensor
temporal comparison, and a continuous multidecade product would additionally
need early-sensor reconstruction, cross-sensor continuity, and multiyear
validation. The original C decision tree builds as a shared library that
serves as the reference oracle, and a vectorized NumPy port reproduces it cell
for cell at zero mismatches over fifteen million tested cells. Of the 42
instrumented conditions in the tree, 38 are satisfiable and all 38 are
exercised. The remaining four are provably unreachable in the recovered source
and are reported rather than repaired. The product writers emit daily, weekly, and monthly Climate and
Forecast (CF) compliant NetCDF files, and the index has been validated against
references that span the modern record, two physically independent and
two sharing the index's microwave measurement family: ESA Climate Change
Initiative soil moisture, ERA5-Land soil moisture, U.S. Climate Reference
Network in-situ measurements, and Surface Water Microwave Product Series
inundation fraction.

## Publication status

A manuscript reporting this reconstruction and its validation is under review at
the American Meteorological Society's Journal of Atmospheric and Oceanic
Technology, submitted November 2026. It has not been peer reviewed, and no
result here should be cited as reviewed work. This note will be replaced by the
citation if and when the paper is accepted.

## Selected results

One month of the reconstructed product from SSMIS, July 2023, showing the three
outputs the decision tree returns for every land cell. Only the wetness index is
validated here. The retrieval temperature and the snow flag are reproduced as
algorithm outputs and are not evaluated as products:

![Reconstructed monthly product](docs/figures/fig_product.png)

The wetness index beside the Surface Water Microwave Product Series inundation
fraction for July 2016, co-located over land. High index values fall where
the reference places surface water, with an area-weighted rank correlation of
0.57 and a reference water fraction about 4.2 times higher where the index
fires than where it is silent. The index fires on more cells than the reference calls inundated, so the
false alarm ratio at this untuned operating point is near 0.70:

![Wetness index and SWAMPS inundation](docs/figures/fig_swamps.png)

The preregistered transfer test, in which the months, references, statistics and
thresholds were fixed in writing before the reference data was obtained. The
result holds across a sensor change, a satellite change and 18 years, and the
1998 arm needs no spectral adjustment because SSM/I measures 85.5 GHz directly:

![Preregistered transfer between sensor eras](docs/figures/fig_transfer.png)

A plain-language guide to the whole reconstruction, with these and the other
figures explained, is in
[docs/Plain_Explainer_Surface_Wetness_Index.md](docs/Plain_Explainer_Surface_Wetness_Index.md).

## Principal Investigator

Hilawe Semunegus (NOAA's Center for Advanced Satellite and Environmental
Information, CASEI) is the Principal Investigator for the project, responsible
for the modern reimplementation, validation, and stewardship of the rebuilt
record. Alan Basist is the original algorithm author and is credited as such in
all derived products. The algorithm itself stands in the NOAA passive-microwave
hydrology lineage of Norman Grody, Ralph Ferraro, and colleagues that produced
the SSM/I hydrological product family in the 1990s.

## What is here

- **C engine** (`src/`): the original 42-node Surface Wetness Index decision tree
  (`sig_recog.c`), wrapped as a shared library through `swi_api.c` so the
  Python port can call it through ctypes. The library is the reference oracle
  for the modern port and is built with `make` in `src/`.
- **NumPy port** (`python/swi/core_numpy.py`): a vectorized reimplementation
  that reproduces the C oracle bit for bit on the integer outputs and exactly
  on the float32 outputs across the full byte input domain.
- **Channel conventions** (`python/swi/channels.py`): the seven-channel byte
  packing (brightness temperature minus 70 K) inherited from the original
  daily one-third degree grids, retained here on the 0.25 degree CSU input,
  and the output sentinels.
- **CSU FCDR gridded reader** (`python/swi/io_csu_grid.py`): direct ingest of
  the CSU Brightness Temperature Fundamental Climate Data Record daily 0.25
  degree gridded product, for SSM/I, SSMIS, and AMSR2 sensors.
- **85 to 91 GHz spectral calibration** (`python/swi/calib_8591.py`): the
  fitted correction that lets the algorithm, originally tuned at 85.5 GHz,
  run consistently on the SSMIS 91.655 GHz channel. The fit is derived from
  the F-15 and F-16 overlap in 2006.
- **Product writers** (`python/swi/product.py`, `python/swi/monthly.py`):
  daily, weekly, and monthly CF and Attribute Convention for Data Discovery
  compliant NetCDF outputs with honest provenance metadata.
- **Validation harness** (`python/swi/validate.py`, `python/swi/io_esacci.py`,
  `python/swi/io_era5.py`, `python/swi/io_uscrn.py`): co-location and skill
  metrics (rank correlation, anomaly correlation, detection contrast,
  categorical scores) against ESA CCI soil moisture, ERA5-Land, USCRN
  in-situ, and SWAMPS inundation.
- **Tests** (`python/tests/`): a pytest suite covering channel packing,
  calibration, grid geometry, NetCDF product invariants, validation
  metrics, and a deterministic bitwise regression of the NumPy port against
  the C oracle on randomized full-domain samples. Continuous integration
  runs the suite on every push.

## Running the tests

```bash
pip install -r requirements-test.txt
make -C src                  # build the C oracle (libswi.{so,dylib})
cd python && python -m pytest tests
```

Tests that need third-party reference data skip cleanly when those files are
not present, so the suite runs on any host with a C compiler and the
scientific Python stack. The regression test against the C oracle generates
its own synthetic input and always runs.

## Scientific and engineering highlights

- A modern reimplementation of an empirical algorithm whose original
  source had drifted across two decades, validated to a zero-mismatch
  regression against the original C decision tree on fifteen million tested
  cells, exercising all 38 satisfiable conditions of the 42 instrumented.
- A continuous 1987 to present input through the CSU Brightness Temperature
  FCDR, intercalibrated across the DMSP morning and late-morning constellation
  chains by NOAA-stewarded reprocessing.
- Validation against reference datasets, two of them physically independent and
  two sharing the index's microwave measurement family, shows the index
  corresponds spatially with surface water, with detection contrast in the
  range expected from the original literature, rather than a quantitative soil
  moisture proxy. That framing matches what Basist and colleagues argued in
  the original 1998 and 2001 papers.
- The binary and NetCDF data contracts (channel order, byte packing, asc and
  dsc pass separation, CF metadata) are pinned by the test suite, not just
  documentation.

## Sibling project

Forward research that uses the same SSM/I and SSMIS brightness-temperature
record to derive a physically based land surface microwave emissivity, in
combination with the NOAA GridSat-B1 cloud-cleared infrared product, lives
in [github.com/hilawe/surface-wetness-lsme](https://github.com/hilawe/surface-wetness-lsme).
The two repositories share a minimal core of channel and grid conventions
but otherwise stand alone.

## References

The algorithm is grounded in these papers:

- Basist, A., N. C. Grody, T. C. Peterson, and C. N. Williams (1998).
  Using the Special Sensor Microwave/Imager to monitor land surface
  temperatures, wetness, and snow cover.
  Journal of Applied Meteorology 37(9), 888 to 911.
- Basist, A., C. Williams Jr., N. Grody, T. F. Ross, S. Shen, A. T. C. Chang,
  R. Ferraro, and M. J. Menne (2001). Using the Special Sensor Microwave
  Imager to monitor surface wetness.
  Journal of Hydrometeorology 2(3), 297 to 308.

The CSU Brightness Temperature FCDR used as input is documented in:

- Berg, W., R. Kroodsma, C. D. Kummerow, and D. S. McKague (2018).
  Fundamental climate data records of microwave brightness temperatures.
  Remote Sensing 10(8), 1306.

## License

Public domain under Creative Commons Zero 1.0 (see `LICENSE`).
