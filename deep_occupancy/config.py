from collections import defaultdict


satbird_covariates = [
    'bio01',
    'bio02',
    'bio03',
    'bio04',
    'bio05',
    'bio06',
    'bio07',
    'bio08',
    'bio09',
    'bio10',
    'bio11',
    'bio12',
    'bio13',
    'bio14',
    'bio15',
    'bio16',
    'bio17',
    'bio18',
    'bio19',
    "orcdrc",
    "phihox",
    "cecsol",
    # "bdticm",
    "clyppt",
    "sltppt",
    "sndppt",
    "bldfie",
]

# default_covariates = [
#     "latitude",
#     "longitude",
#     "aboveground_biomass",
#     "avg_precip",
#     "avg_temp",
#     "elevation",
#     "landcover",
#     "ocs_0-30cm_mean",
# ]

default_covariates = satbird_covariates

natural_state_soc_categories = [
    "Coarse roots",
    "Coarse wood",
    "Fine litter",
    "Fine root",
    "Large tree",
    "Living grass biomass",
    "Small tree",
]

natural_state_soc_depths = [
    "MgC_ha_0-15",
    "MgC_ha_15-30",
    "MgC_ha_30-50",
    "MgC_ha_sum",
]

natural_state_soc_targets = natural_state_soc_categories + natural_state_soc_depths


# TODO: make this configurable / use subset of Snapshot USA deployments as test set
wildlife_insights_test_project_ids = {
    "145625598251_2004778_840_p287",
    "437283855702_2003286_4435_snapshot_usa_2021",
    "145625598251_2004415_858_snapshot_usa_2022",
    "145625598251_2006496_506_snapshot_usa_2023",
}

default_backbone_names = {
    "image": "dinov2_vitb14",
    "sat": "dinov2_vitb14",
}

sat_feature_dims = dict(
    efm=64,
    legacy=768,
    terratorch_prithvi_eo_v2_300=1024,
    terratorch_prithvi_eo_v1_100=1024,  # TODO: check if this is correct
    galileo_base=768,  # TODO: check if this is correct
    taxabind=512,
    dinov2_vits14=384,
    dinov2_vitb14=768,
    tessera=128,
)

image_feature_dims = dict(
    dinov2_vits14=384,
    dinov2_vitb14=768,
    clip=512,
    taxabind=512,
    speciesnet=1280,
    megadetector=1280,
    bioclip=512,
)

# sat_dims = defaultdict(lambda: (3, 224, 224))
sat_dims = defaultdict(lambda: 768)
sat_dims.update(sat_feature_dims)

# image_dims = defaultdict(lambda: (3, 224, 224))
image_dims = defaultdict(lambda: 768)
image_dims.update(image_feature_dims)

supervision_dims = dict(
    biomass=1,
    diversity=1,
) | {k: 1 for k in natural_state_soc_targets}