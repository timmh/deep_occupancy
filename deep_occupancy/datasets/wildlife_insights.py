import os
from datetime import datetime
import numpy as np
from pathlib import Path
import pandas as pd
import geopandas as gpd
import torch
from tqdm import tqdm
from joblib import Memory
import filelock
import math
from scipy.spatial.distance import cdist
from sklearn.model_selection import train_test_split
from deep_occupancy.utils import batch_collate_ignore_none, load_image, load_sat, default_image_transform, default_image_transform_train
from deep_occupancy.config import default_covariates, wildlife_insights_test_project_ids
from deep_occupancy.earthengine import get_covariates, get_efm_features_v2



def get_rs_features(*args, **kwargs):
    raise NotImplementedError("get_rs_features is not available")

def tessera_sample_value(*args, **kwargs):
    raise NotImplementedError("tessera_sample_value is not available")


memory = Memory(os.path.join(os.path.dirname(__file__), "..", "..", "cache", "wildlife_insights_dataset"))


@memory.cache
def load_df(base_dir, filter_region=None):
    df_blanks = pd.read_pickle(base_dir / "dataframes" / "wi_blank_images.pkl")
    df_location_features = pd.read_pickle(base_dir / "dataframes" / "wi_locations_features.pkl")

    if filter_region is not None:
        world = gpd.read_file("https://naciscdn.org/naturalearth/110m/cultural/ne_110m_admin_0_countries.zip")

        mask = np.ones(len(world), dtype=bool)
        for k, v in filter_region.items():
            mask = mask & (world[k] == v)

        world = world[mask]

        gdf_blanks = gpd.GeoDataFrame(
            df_blanks,
            geometry=gpd.points_from_xy(df_blanks["Longitude"], df_blanks["Latitude"]),
            crs="EPSG:4326",
        )
        gdf_blanks = gpd.sjoin(
            gdf_blanks,
            world,
            how="inner",
        )
        
        # only keep rows in df_blanks that are in gdf_blanks
        df_blanks = df_blanks[df_blanks["Project_Name"].isin(gdf_blanks["Project_Name"]) & df_blanks["Deployment_Location_ID"].isin(gdf_blanks["Deployment_Location_ID"])]

    # filter df_blanks to include only DateTimes between 09 am and 03 pm
    df_blanks["Date_Time"] = pd.to_datetime(df_blanks["Date_Time"].str.replace(" ", "T").str.replace("Z", "") + "Z", format="mixed", errors="raise")
    df_blanks = df_blanks[
        (df_blanks["Date_Time"].dt.hour >= 9) & (df_blanks["Date_Time"].dt.hour <= 15)
    ]

    # filter df_blanks to include only the first image for each location
    df_blanks = df_blanks.groupby(["Project_Name", "Deployment_Location_ID"]).first().reset_index()

    # join df_blanks with df_location_features on Latitude and Longitude
    df = df_blanks.merge(
        df_location_features,
        left_on=["Latitude", "Longitude"],
        right_on=["Latitude", "Longitude"],
        how="left",
    )

    # remove rows with missing values
    df = df.dropna()

    return df


class WildlifeInsightsDataset(torch.utils.data.Dataset):
    def __init__(self, base_dir: Path, image_dir: Path, split: str, modalities: set, image_backbone="dinov2_vits14", sat_backbone="efm", split_seed=0, sat_datetime=datetime(2023, 6, 1), filt=None, sat_feature_scale=30):
        
        self.base_dir = base_dir
        self.image_dir = image_dir

        self.df = load_df(base_dir, filter_region=filt)

        assert split in ["train", "val", "test", "all"]

        if split == "all":
            print("WARNING: Using all data")
        else:
            # projects = train_test_split(self.df["Project_Name"].unique(), test_size=0.2, random_state=split_seed)[dict(train=0, val=0, test=1)[split]]
            projects = wildlife_insights_test_project_ids if split == "test" else list(set(self.df["Project_Name"].unique()) - set(wildlife_insights_test_project_ids))
            self.df = self.df[self.df["Project_Name"].isin(projects)]
            if split in {"train", "val"}:
                self.df = train_test_split(self.df, test_size=0.1, random_state=split_seed)[dict(train=0, val=1)[split]]

        self.sat_dir = self.base_dir / "sat" / "tiles"
        
        # # TODO: remove filtering
        # sat_available_projects = np.array(list(set((os.path.basename(x).split("___")[0].replace("hls_image_", ""), os.path.splitext(os.path.basename(x).split("___")[1])[0]) for x in glob.glob(str(self.sat_dir / "*.tif")))))
        # self.df = self.df[self.df["Project_Name"].isin(sat_available_projects[:, 0]) & self.df["Deployment_Location_ID"].isin(sat_available_projects[:, 1])]

        self.modalities = modalities

        self.image_backbone = image_backbone

        self.sat_backbone = sat_backbone

        self.sat_datetime = sat_datetime
        
        self.supervision_type = ["biomass"]

        self.transform = default_image_transform if split != "train" else default_image_transform_train

        self.sat_feature_scale = sat_feature_scale

        self.df["loc_id"] = self.df["Project_Name"] + "___" + self.df["Deployment_Location_ID"].astype(str)
        invalid_loc_ids = self.get_invalid_indices()
        self.df = self.df[~self.df["loc_id"].isin(invalid_loc_ids)]

    def __len__(self):
        return len(self.df)
    
    def is_idx_valid(self, idx):
        row = self.df.iloc[idx]
        image_path = row["FilePath"].replace("gs://", str(self.image_dir) + "/")
        # image_feature_path = os.path.join(self.base_dir, "image_features", self.image_backbone, f"{row['FilePath'].replace('gs://', '').replace('/', '___').split('.')[0]}.pt")
        sat_path = os.path.join(self.sat_dir, row["Project_Name"] + "___" + str(row["Deployment_Location_ID"]) + ".png")

        if not os.path.exists(image_path) and "image" in self.modalities:
            return False
        if not os.path.exists(sat_path) and "sat" in self.modalities:
            return False
        # if not os.path.exists(image_feature_path) and "image_feature" in self.modalities:
        #     return False

        return True
    
    def get_invalid_indices(self):
        cache_dir = Path(os.path.dirname(__file__)) / ".." / ".." / "cache"
        invalid_file = cache_dir / f"invalid_loc_ids.txt"
        if not invalid_file.exists():
            return []
        else:
            with open(invalid_file, "r") as f:
                return [line.strip() for line in f.readlines()]
    
    def mark_invalid(self, loc_id):
        raise RuntimeError(f"Did not expect to mark {loc_id} as invalid.")
        print(f"Marking {loc_id} as invalid")
        cache_dir = Path(os.path.dirname(__file__)) / ".." / ".." / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        lock_file = cache_dir / f"invalid_loc_ids.lock"
        with filelock.FileLock(lock_file):
            invalid_file = cache_dir / f"invalid_loc_ids.txt"
            with open(invalid_file, "a") as f:
                f.write(loc_id + "\n")

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        loc_id = row["loc_id"]
        image_id = os.path.splitext(row["FilePath"].replace("gs://", "").replace("/", "___"))[0]
        image_path = row["FilePath"].replace("gs://", str(self.image_dir) + "/")
        image_feature_path = os.path.join(self.base_dir, "image_features", self.image_backbone, f"{image_id}.pt")

        image = None
        try:
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Image not found: {image_path}")
            if "image" in self.modalities:
                image = load_image(image_path)
        except Exception as e:
            self.mark_invalid(loc_id)
            tqdm.write(f"Could not load image: {image_path} due to {e}")
            
            # TODO
            # return None
            return self.__getitem__((idx + 1) % len(self))
        
        image_feature = None
        try:
            if "image_feature" in self.modalities:
                if not os.path.exists(image_feature_path):
                    raise FileNotFoundError(f"Image feature not found: {image_feature_path}")
                image_feature = torch.load(image_feature_path)
        except Exception as e:
            self.mark_invalid(loc_id)
            tqdm.write(f"Could not load image feature: {image_feature_path} due to {e}")
            # TODO
            # return None
            return self.__getitem__((idx + 1) % len(self))

        sat = None
        sat_path = os.path.join(self.sat_dir, row["Project_Name"] + "___" + str(row["Deployment_Location_ID"]) + ".png")
        if "sat" in self.modalities:
            if not os.path.exists(sat_path):
                self.mark_invalid(loc_id)
                tqdm.write(f"Satellite image not found: {sat_path}")
                # TODO
                # return None
                return self.__getitem__((idx + 1) % len(self))
            sat = load_sat(sat_path)

        sat_feature = None
        if "sat_feature" in self.modalities:
            # if self.sat_backbone == "efm":
            #     sat_feature = row[[c for c in self.df.columns if c.startswith("A") and len(c) == 3]].values.astype(np.float32)
            if self.sat_backbone == "efm":
                sat_feature = get_efm_features_v2(row["Longitude"], row["Latitude"], row["Date_Time"].year, scale=self.sat_feature_scale)
            elif self.sat_backbone == "tessera":
                sat_feature = tessera_sample_value(row["Latitude"].item(), row["Longitude"].item())
                if sat_feature is None:
                    tqdm.write(f"Could not load tessera features for coordinates {row['Latitude']}, {row['Longitude']}, skipping")
                    # TODO
                    # return None
                    self.mark_invalid(loc_id)
                    return self.__getitem__((idx + 1) % len(self))
            else:
                try:
                    sat_feature = get_rs_features(
                        (row["Longitude"], row["Latitude"]),
                        dt=row["Date_Time"],
                        size_pixels=224,
                        model_type=self.sat_backbone,
                    ).detach().cpu().numpy()
                except Exception as e:
                    self.mark_invalid(loc_id)
                    tqdm.write(f"Could not load {self.sat_backbone} features for coordinates {row['Latitude']}, {row['Longitude']} due to {e}")
                    sat_feature = np.nan
            if np.isnan(sat_feature).any():
                self.mark_invalid(loc_id)
                tqdm.write(f"Could not load {self.sat_backbone} features for coordinates {row['Latitude']}, {row['Longitude']}, skipping")
                # TODO
                # return None
                return self.__getitem__((idx + 1) % len(self))

        # covariates = None
        # if "covariates" in self.modalities:
        #     raise NotImplementedError("Covariates are not currently supported")
        #     # TODO: restricting the set of covariates to be comparable to iSatNatPlusPlus dataset. Revisit this later.
        #     covariates = row[default_covariates].values.astype(np.float32)
        #     # covariates = row[default_covariates].values.astype(np.float32)

        covariates = get_covariates(
            row["Longitude"],
            row["Latitude"],
            covariates=default_covariates,
        )

        if np.isnan(covariates).any():
            self.mark_invalid(loc_id)
            tqdm.write(f"Could not load covariates for coordinates {row['Latitude']}, {row['Longitude']}, skipping")
            # TODO
            # return None
            return self.__getitem__((idx + 1) % len(self))

        return dict(
            id=loc_id,          
            latitude=row["Latitude"],
            longitude=row["Longitude"],  
            image=image,
            image_path=image_path,
            image_feature=image_feature,
            sat=sat,
            sat_path=sat_path,
            sat_feature=sat_feature,
            covariates=covariates,
            biomass=row["ocs_0-30cm_mean"],
        )
    

def split(strategy, project_ids, latitudes_all, longitudes_all, observations, random_seed=42):
    """
    Split the dataset into training and test sets based on the specified strategy.
    
    Args:
        strategy (str): The splitting strategy to use.
        project_ids (np.ndarray): Array of all project IDs.
        latitudes_all (np.ndarray): Array of all latitudes.
        longitudes_all (np.ndarray): Array of all longitudes.
    
    Returns:
        tuple: A tuple containing the training and test masks.
    """
    ssa_mask = np.array([pid in wildlife_insights_test_project_ids for pid in project_ids])
    
    # TODO: this is a very rough approximation, we should use a more precise method to determine if a project is in the USA
    usa_mask = (latitudes_all > 24.396308) & (latitudes_all < 49.384358) & (longitudes_all > -125.0) & (longitudes_all < -66.93457)
    
    if strategy == "random":
        n_samples = len(project_ids)
        rng = np.random.default_rng(random_seed)  # For reproducibility
        train_mask = rng.random(n_samples) < 0.8
        test_mask = ~train_mask
    elif strategy == "global_to_ssa":
        train_mask = ~ssa_mask
        test_mask = ssa_mask
    elif strategy == "usa_to_ssa":
        train_mask = usa_mask & ~ssa_mask
        test_mask = usa_mask & ssa_mask
    elif strategy == "usa_to_usa_stratified":
        # Stratified split within the USA
        usa_mask = (latitudes_all > 24.396308) & (latitudes_all < 49.384358) & (longitudes_all > -125.0) & (longitudes_all < -66.93457)
        usa_project_ids = project_ids[usa_mask]
        usa_observations = observations[usa_mask]
        usa_mean_observations = np.nanmean(usa_observations, axis=1)

        def geo_dist_km(a_lat, a_lon, b_lat, b_lon):
            r = 6371.0
            d_lat = math.radians(b_lat - a_lat)
            d_lon = math.radians(b_lon - a_lon)
            h = (math.sin(d_lat / 2)**2
                 + math.cos(math.radians(a_lat))
                 * math.cos(math.radians(b_lat))
                 * math.sin(d_lon / 2)**2)
            return 2 * r * math.asin(math.sqrt(h))

        unique_project_list = np.unique(usa_project_ids)
        project_info = []
        for pid in unique_project_list:
            mask_pid = (project_ids == pid)
            project_info.append((
                pid,
                latitudes_all[mask_pid].mean(),
                longitudes_all[mask_pid].mean(),
                np.nanmean(observations[mask_pid])
            ))
        project_info.sort(key=lambda x: x[3])  # sort by mean observation

        train_projects, test_projects = [], []
        for pid, lat, lon, obs_val in project_info:
            too_close = any(geo_dist_km(lat, lon, tp[1], tp[2]) < 10 for tp in train_projects)
            if not too_close:
                train_projects.append((pid, lat, lon, obs_val))
            else:
                test_projects.append((pid, lat, lon, obs_val))

        train_mask = np.isin(project_ids, [p[0] for p in train_projects])
        test_mask = np.isin(project_ids, [p[0] for p in test_projects])
    else:
        raise ValueError(f"Unknown splitting strategy: {strategy}")
    
    return train_mask, test_mask


def merge_with_observations(ids_all, latitudes_all, longitudes_all, features_modalities, image_paths_all=None, sat_paths_all=None):




    wi_version = "allspecies"
    shape = tuple(np.loadtxt(os.path.join(os.path.dirname(__file__), "..", "..", "data", f"wi_db_computer_vision_occupancy_y_top25species_shape_{wi_version}.txt"), dtype=int))
    result_array = np.memmap(os.path.join(os.path.dirname(__file__), "..", "..", "data", f"wi_db_computer_vision_occupancy_y_top25species_{wi_version}.npy"), dtype=np.float32, mode="r", shape=shape)
    location_map_df = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "..", "data", f"wi_db_computer_vision_location_map_{wi_version}.csv"), index_col="Project_Location")
    species_map_df = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "..", "data", f"wi_db_computer_vision_species_map_{wi_version}.csv"))

    # Extract unique project IDs and create 5-fold cross-validation splits
    project_ids = np.array([e.split("___")[0] for e in ids_all])
    unique_project_ids = np.unique(project_ids)

    # kfold = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    # for fold, (train_project_indices, test_project_indices) in enumerate(kfold.split(unique_project_ids)):
    # for split_strategy in ["usa_to_ssa", "global_to_ssa", "random"]:
    # for split_strategy in ["usa_to_ssa", "usa_to_usa_stratified"]:
    for split_strategy in ["usa_to_ssa"]:  # TODO!!!
        fold = 0
        mask_train, mask_test = split(split_strategy, project_ids, latitudes_all, longitudes_all, observations=None)

        train_project_ids = np.unique(project_ids[mask_train])
        test_project_ids = np.unique(project_ids[mask_test])

        import time
        dist_start_time = time.monotonic()
        def haversine_km(lat1, lon1, lat2, lon2):
            R = 6371.0
            dlat = np.radians(lat2 - lat1)
            dlon = np.radians(lon2 - lon1)
            a = (np.sin(dlat / 2)**2
                + np.cos(np.radians(lat1))
                * np.cos(np.radians(lat2))
                * np.sin(dlon / 2)**2)
            return 2 * R * np.arcsin(np.sqrt(a))

        train_coords_orig = np.column_stack([latitudes_all[mask_train], longitudes_all[mask_train]])
        test_coords_orig = np.column_stack([latitudes_all[mask_test], longitudes_all[mask_test]])

        dist_matrix = cdist(test_coords_orig, train_coords_orig, lambda a, b: haversine_km(a[0], a[1], b[0], b[1]))
        too_close = dist_matrix.min(axis=0) < 10
        mask_train[mask_train] &= ~too_close
        dist_end_time = time.monotonic()
        print(f"Distance calculation took {dist_end_time - dist_start_time:.2f} seconds")
        print(f"Removed {too_close.sum()} train samples that were too close to test samples")

        train_coords_filtered = np.column_stack([latitudes_all[mask_train], longitudes_all[mask_train]])
        test_coords_filtered = np.column_stack([latitudes_all[mask_test], longitudes_all[mask_test]])
        train_coords = train_coords_filtered
        test_coords = test_coords_filtered

        ids_train_orig = ids_all[mask_train]
        ids_test_orig = ids_all[mask_test]

        ids_train = ids_train_orig
        ids_test = ids_test_orig

        site_idx_train = location_map_df["Location_Index"][ids_train]
        observations_train = result_array[:, site_idx_train]

        site_idx_test = location_map_df["Location_Index"][ids_test]
        observations_test = result_array[:, site_idx_test]

        feature_sets_train = {k: v[mask_train] for k, v in features_modalities.items()}
        feature_sets_test = {k: v[mask_test] for k, v in features_modalities.items()}

        image_paths_test_orig = image_paths_all[mask_test] if image_paths_all is not None else None
        sat_paths_test_orig = sat_paths_all[mask_test] if sat_paths_all is not None else None
        image_paths_test = image_paths_test_orig
        sat_paths_test = sat_paths_test_orig

        for taxon_id, taxon_idx, scientific_name in tqdm(zip(species_map_df["WI_taxon_id"], species_map_df["Species_Index"], species_map_df["Scientific_Name"]), total=len(species_map_df)):

            site_idx_all = location_map_df["Location_Index"][ids_all]
            observations_all = result_array[taxon_idx, site_idx_all]

            error = None

            y_train_orig = observations_train[taxon_idx].copy()
            y_test_orig = observations_test[taxon_idx].copy()

            yield y_train_orig, y_test_orig, feature_sets_train, feature_sets_test, image_paths_test, sat_paths_test, error, scientific_name, taxon_id, train_coords, test_coords


if __name__ == "__main__":
    # simple test of the dataset
    
    dataset = WildlifeInsightsDataset(
        base_dir=Path("/archive/vision/beery/multimodal_datasets/wildlife_insights"),
        image_dir=Path("/archive/vision/beery/wildlife_insights"),
        split="all",
        modalities={"sat_feature"},
    )

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=128,
        shuffle=False,
        num_workers=8,
        collate_fn=batch_collate_ignore_none,
    )
    with torch.inference_mode():

        for i, batch in tqdm(enumerate(dataloader), total=len(dataloader)):
            pass