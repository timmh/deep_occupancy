import os
import math
from collections import defaultdict
import ee
import numpy as np
from functools import cache
from joblib import Memory



memory = Memory(os.path.join(os.path.dirname(__file__), "..", "cache", "earthengine"))


@cache
def initialize():
    ee.Initialize()


@memory.cache
def get_efm_features_v2(longitude, latitude, year=2021, scale=30):
    initialize()

    efm = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL')
    feature_dim = 64

    point = ee.Geometry.Point([longitude, latitude])
    feature = ee.Feature(point)

    fc = ee.FeatureCollection([feature])

    # clip year to valid range
    year = max(2017, min(year, 2024))

    try:
        # sample the EFM for the specified year
        sampled = efm.filterDate(f'{year}-01-01', f'{year + 1}-01-01').median().sampleRegions(collection=fc, scale=scale)

        info = sampled.getInfo()
        all_features = info["features"]

        return np.array(list(all_features[0]["properties"].values())).astype(np.float32)
    except Exception as e:
        print(f"Error processing point ({longitude}, {latitude}): {e}")
        return np.full((feature_dim,), np.nan).astype(np.float32)


@memory.cache
def get_covariates(longitude, latitude, covariates):
    initialize()
    ocs_image = ee.Image('projects/soilgrids-isric/ocs_mean').select("ocs_0-30cm_mean")

    temp_collection = (ee.ImageCollection('ECMWF/ERA5/MONTHLY')
                    .filterDate('2015-01-01', '2020-01-01')
                    .select('mean_2m_air_temperature'))
    temp_image = temp_collection.mean().rename('avg_temp')

    precip_collection = (ee.ImageCollection('UCSB-CHG/CHIRPS/PENTAD')
                        .filterDate('2015-01-01', '2020-01-01')
                        .select('precipitation'))
    precip_image = precip_collection.mean().rename('avg_precip')

    elev_image = ee.Image('NASA/NASADEM_HGT/001').select('elevation')

    landcover_collection = (ee.ImageCollection('MODIS/061/MCD12Q1')
                            .filterDate('2020-01-01', '2020-12-31')
                            .select('LC_Type1'))
    landcover_image = landcover_collection.mode().rename('landcover')

    aboveground_biomass_collection = (ee.ImageCollection('NASA/ORNL/biomass_carbon_density/v1')
                                    .select('agb'))
    aboveground_biomass_image = aboveground_biomass_collection.mean().rename('aboveground_biomass')

    bioclim = ee.Image('WORLDCLIM/V1/BIO')


    orcdrc = ee.Image('projects/soilgrids-isric/ocd_mean').select("ocd_15-30cm_mean").rename("orcdrc")
    phihox = ee.Image('projects/soilgrids-isric/phh2o_mean').select("phh2o_15-30cm_mean").rename("phihox")
    cecsol = ee.Image('projects/soilgrids-isric/cec_mean').select("cec_15-30cm_mean").rename("cecsol")
    # bdticm = None
    clyppt = ee.Image('projects/soilgrids-isric/clay_mean').select("clay_15-30cm_mean").rename("clyppt")
    sltppt = ee.Image('projects/soilgrids-isric/silt_mean').select("silt_15-30cm_mean").rename("sltppt")
    sndppt = ee.Image('projects/soilgrids-isric/sand_mean').select("sand_15-30cm_mean").rename("sndppt")
    bldfie = ee.Image('projects/soilgrids-isric/bdod_mean').select("bdod_15-30cm_mean").rename("bldfie")


    soilgrids_satbird = ee.Image.cat([
        orcdrc,
        phihox,
        cecsol,
        # bdticm,
        clyppt,
        sltppt,
        sndppt,
        bldfie
    ])

    full_image = ee.Image.cat([
        ocs_image
            .addBands(temp_image)
            .addBands(precip_image)
            .addBands(elev_image)
            .addBands(landcover_image)
            .addBands(aboveground_biomass_image),
        bioclim,
        soilgrids_satbird,
    ])

    categorical_bands = {"landcover": 17}
    band_size = defaultdict(lambda: 1, dict(
        **categorical_bands,
        latitude=1,
        longitude=2,
    ))
    covariate_shape = sum([band_size[key] for key in covariates])

    point = ee.Geometry.Point([longitude, latitude])
    feature = ee.Feature(point)

    fc = ee.FeatureCollection([feature])

    try:
        sampled = full_image.sampleRegions(collection=fc, scale=250)

        info = sampled.getInfo()
        all_features = info["features"]

        covariate_keys = list(all_features[0]["properties"].keys())
        covariate_values = list(all_features[0]["properties"].values())

        covariate_keys = [key for key in covariate_keys if key in covariates]
        covariate_values = [covariate_values[idx] for idx, key in enumerate(covariate_keys) if key in covariates]

        covariate_values_final = []
        for key in covariates:
            if key == "latitude":
                # append latitude
                covariate_values_final.append(math.sin(math.radians(latitude)))
            elif key == "longitude":
                # append longitude
                covariate_values_final.append(math.sin(math.radians(longitude)))
                covariate_values_final.append(math.cos(math.radians(longitude)))
            elif key in categorical_bands:
                # one-hot encode categorical bands
                one_hot = np.zeros((categorical_bands[key],))
                try:
                    one_hot[all_features[0]["properties"]["landcover"] - 1] = 1
                except:
                    pass
                covariate_values_final.extend(one_hot)
            else:
                # append continuous bands
                try:
                    covariate_values_final.append(all_features[0]["properties"][key])
                except:
                    covariate_values_final.append(np.nan)

        covariate_values_final = np.array(covariate_values_final).astype(np.float32)
        assert covariate_values_final.shape == (covariate_shape,)
        return covariate_values_final
    except Exception as e:
        print(f"Error processing point ({longitude}, {latitude}): {e}")
        return np.full((covariate_shape,), np.nan).astype(np.float32)


if __name__ == "__main__":
    # Example usage
    longitude = -72.2275039
    latitude = 42.5159014
    # covariates = ["avg_temp", "avg_precip", "elevation", "landcover", "aboveground_biomass"]

    from mm2.config import default_covariates
    covariate_values = get_covariates(longitude, latitude, default_covariates)
    print("Covariate Values:", covariate_values)