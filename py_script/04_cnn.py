#04 CNN: spotting lost housing in NAIP imagery
# 
#
# I wanted to see if a convolutional neural network could spot houses that were lost after Hurricane Sandy, using the 2011 and 2013 NAIP aerial photos. The idea is to train a model on a hand-labeled sample of sites, then use it to score all of CD14 and see how many homes were lost that PLUTO and the Housing Database missed.
# I had to hand label a sample of site but much of the code here is done with the help of claude
#
#
#
# Compares **2011 (pre-Sandy)** and **2013 (post-Sandy)** NAIP aerial photos for Queens CD14 to find homes that disappeared after Hurricane Sandy (October 2012).
# 
# **What this notebook is used for:** an independent check on **Breezy Point**, where PLUTO can't see single houses (the whole co-op is 3 tax lots) and demolition permits miss houses that were destroyed outright.
# The main tool is the **change score** (how different a building looks in 2013 vs 2011), checked against a hand-labeled sample. The trained models are kept as an appendix and are not used in the memo.
# 
# Steps:
# 1. Load the 2011 parcels from 02 and flag the unusual lots (co-ops, condos, big developments)
# 2. Build labels: DOB demolition filings, Housing Database demolitions completed before the 2013 photo, and PLUTO unit loss with record-only changes set aside (same rule as 02)
# 3. Make one **site** (an image center point) per lot, or per building on the co-op lots, including the co-op buildings built after 2011 (likely rebuilt after Sandy)
# 4. Download NAIP 2011 and 2013 for all of CD14
# 5. Cut a small image chip around every site for both years
# 6. Turn each chip into 512 numbers with a pretrained ResNet18 (runs on CPU), then a change score per site
# 7. Draw a sample for hand labeling, then use those labels to pick a cut-off and measure accuracy
# 8. Estimate how many Breezy Point buildings were lost, and compare with DOB and the Housing Database
# 9. Check 02's cleared lots against the change score
# 10. Look at the same Breezy Point sites in the 2015, 2017, 2019 and 2022 photos to see rebuilding
# 11. Save the layer, table and figure for the deliverable
# - Appendix: supervised models and their sensitivity check
# 
# Everything slow is saved to `data/` the first time, so re-running the notebook skips it.

# %%
#importing everything for this notebook
from pathlib import Path
import time

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import requests
from shapely.geometry import box
from PIL import Image

import rasterio
from rasterio.merge import merge
from rasterio.windows import Window
import pystac_client
import planetary_computer

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights

from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix

# %%
#settings you can change
PILOT = False      #True = only the west end (Breezy Point to Rockaway Park) for a quick test, False = all of CD14
CHIP_SIZE = 48     #chip width in pixels, NAIP pixels are 1 m so 48 = 48 m x 48 m
MODEL_SIZE = 128   #chips get resized to this before going into ResNet18
BATCH_SIZE = 64    #how many chips go through ResNet18 at once
SEED = 14          #makes the random parts repeatable

#no GPU, so everything runs on the CPU. 8 of the 12 cores leaves some free for the rest of the computer
device = torch.device("cpu")
torch.set_num_threads(8)

#NAIP comes in UTM zone 18N (meters), so all the image work is done in that CRS
NAIP_CRS = "EPSG:26918"

#"pilot" or "full" goes into every saved file name so the two runs don't mix
RUN = "pilot" if PILOT else "full"

#the 3 Breezy Point co-op lots (same list as 02)
BREEZY = [4163500400, 4163400050, 4163500300]

#the day the 2013 NAIP flight started, a demolition finished before this should show in the photo
PHOTO_2013 = "2013-06-22"

#NYS orthophotos (section 9b): 6 inch pixels, so a 48 m chip is 320 x 320 pixels
HIRES_METERS = 48
HIRES_PX = 320

#folders for the files this notebook saves
Path("data/naip").mkdir(parents=True, exist_ok=True)
Path("data/nys/2012").mkdir(parents=True, exist_ok=True)
Path("data/nys/2014").mkdir(parents=True, exist_ok=True)
Path("data/nys/2022").mkdir(parents=True, exist_ok=True)
Path("data/labels").mkdir(parents=True, exist_ok=True)
Path("data/cnn").mkdir(parents=True, exist_ok=True)
Path("charts/labeling").mkdir(parents=True, exist_ok=True)

print("run:", RUN)

# %% [markdown]
# ## 1. Parcels from 02
# Using the 2011 flagged parcels saved at the end of `02_data_wrangle.ipynb`, since 2011 is what was there before Sandy.

# %%
#loading the flagged parcels from 02
p11 = gpd.read_parquet("data/processed/p11_flagged.parquet")
p13 = gpd.read_parquet("data/processed/p13_flagged.parquet")

#BBL is saved as a decimal number, turning it into a whole number so matching is exact
p11["BBL"] = p11["BBL"].astype("int64")
p13["BBL"] = p13["BBL"].astype("int64")

print(p11.crs.name)
print(len(p11), "lots in 2011, all geometries valid:", p11.is_valid.all())

# %%
#only lots that had homes in 2011 can lose homes
homes = p11[p11["UnitsRes"] > 0].copy()

print(len(homes), "lots with homes in 2011")

# %%
#flagging the unusual lots
#condo lots: lot numbers 7501 and up are condo billing lots
homes["condo"] = (homes["BBL"] % 10000) >= 7500

#co-op / bungalow lots: one BBL with 10 or more buildings (Breezy Point, Roxbury, etc)
homes["multi_building"] = homes["NumBldgs"] >= 10

#big developments: 50 or more units on one lot (NYCHA, large co-ops)
homes["major_dev"] = homes["UnitsRes"] >= 50

#any of the three
homes["high_leverage"] = homes["condo"] | homes["multi_building"] | homes["major_dev"]

print(homes[["condo", "multi_building", "major_dev", "high_leverage"]].sum())

# %%
#PLUTO label: lots that had fewer units in 2013 than in 2011, but only where the buildings actually changed
#same record-only rule as 02: units changed but same number of buildings and floor area within 5% = a record change, not a lost home
cols_13 = p13[["BBL", "UnitsRes", "BldgArea", "NumBldgs"]].rename(columns={
    "UnitsRes": "UnitsRes_2013", "BldgArea": "BldgArea_2013", "NumBldgs": "NumBldgs_2013"})

homes = homes.merge(cols_13, on="BBL", how="left")

area_change = (homes["BldgArea_2013"] - homes["BldgArea"]).abs() / homes["BldgArea"]
homes["record_only"] = (homes["NumBldgs_2013"] == homes["NumBldgs"]) & (area_change <= 0.05)

homes["pluto_loss"] = (homes["UnitsRes_2013"] < homes["UnitsRes"]) & ~homes["record_only"]

print((homes["UnitsRes_2013"] < homes["UnitsRes"]).sum(), "lots lost units in PLUTO,",
      homes["pluto_loss"].sum(), "after setting aside record-only changes")

# %% [markdown]
# ## 2. DOB demolition filings
# NYC DOB job filings ([ic3t-wcy2](https://data.cityofnewyork.us/Housing-Development/DOB-Job-Application-Filings/ic3t-wcy2)), demolitions (`job_type = DM`) in community board 414.
# 
# Only filings between Sandy (2012-10-29) and the 2013 NAIP flight (June 2013) count. The filing date is not the demolition date, so a few of these houses may still be standing in the 2013 photo.

# %%
#downloading the demolition filings once and saving them
dob_path = Path("data/labels/dob_demolitions_cd14.csv")

if not dob_path.exists():
    dob_url = "https://data.cityofnewyork.us/resource/ic3t-wcy2.json"
    dob_params = {
        "$select": "job__,job_status,pre__filing_date,block,lot,bin__,house__,street_name,"
                   "building_type,existing_dwelling_units,job_description,gis_latitude,gis_longitude",
        "$where": "job_type='DM' AND community___board='414'",
        "$limit": 50000,
    }
    response = requests.get(dob_url, params=dob_params, timeout=120)
    pd.DataFrame(response.json()).to_csv(dob_path, index=False)

dob = pd.read_csv(dob_path, dtype=str)

print(len(dob), "demolition filings in CD14, all years")

# %%
#keeping filings between Sandy and the 2013 photos
dob["filed"] = pd.to_datetime(dob["pre__filing_date"], format="%m/%d/%Y")
dob_sandy = dob[(dob["filed"] >= "2012-10-29") & (dob["filed"] <= "2013-06-30")]

#one row per job (a job can have more than one document)
dob_sandy = dob_sandy.drop_duplicates("job__")

#dropping garages and sheds, they aren't housing
description = dob_sandy["job_description"].fillna("")
house_number = dob_sandy["house__"].fillna("")
accessory = description.str.contains("GARAGE|ACCESSORY|SHED", case=False) | house_number.str.contains("GAR")
dob_sandy = dob_sandy[~accessory].copy()

#building the BBL from block and lot (Queens borough code is 4)
dob_sandy["BBL"] = 4_000_000_000 + dob_sandy["block"].astype(int) * 10_000 + dob_sandy["lot"].astype(int)

print(len(dob_sandy), "housing demolitions filed after Sandy, on", dob_sandy["BBL"].nunique(), "lots")

# %%
#marking lots that have a demolition filing
homes["dob_demo"] = homes["BBL"].isin(dob_sandy["BBL"])

print(homes["dob_demo"].sum(), "lots with homes have a demolition filing")

# %%
#most filings have their own lat/lon, which matters on co-op lots where one BBL has hundreds of houses
dob_points = dob_sandy.dropna(subset=["gis_latitude", "gis_longitude"])

dob_points = gpd.GeoDataFrame(
    dob_points,
    geometry=gpd.points_from_xy(dob_points["gis_longitude"].astype(float), dob_points["gis_latitude"].astype(float)),
    crs="EPSG:4326",
).to_crs(NAIP_CRS)

print(len(dob_points), "filings with a location")

# %% [markdown]
# ## 2b. Housing Database demolitions
# The DCP Housing Database (downloaded in 02) has the **completion** date of each demolition, which is better than the filing date: a demolition completed before the 2013 flight (June 22, 2013) should be visible in the photo.
# Each job has a point from its building footprint, which matters on the co-op lots.

# %%
#completed demolitions in CD14 finished between Sandy and the 2013 photo
hdb = pd.read_csv("data/external/hdb_cd14.csv", parse_dates=["datecomplt", "datefiled"])

hdb_demo = hdb[
    (hdb["job_type"] == "Demolition")
    & (hdb["job_status"] == "5. Completed Construction")
    & (hdb["datecomplt"] >= "2012-10-29")
    & (hdb["datecomplt"] <= PHOTO_2013)
].copy()

hdb_demo["bbl"] = hdb_demo["bbl"].astype("int64")
#building ID as text with no decimals, to match the DOB bin__ column
hdb_demo["bin"] = hdb_demo["bin"].astype("int64").astype(str)

print(len(hdb_demo), "demolitions completed before the photo,", hdb_demo["bbl"].isin(BREEZY).sum(), "on Breezy Point")

# %%
#marking lots with one of these demolitions
homes["hdb_demo"] = homes["BBL"].isin(hdb_demo["bbl"])

#points for each job
hdb_points = gpd.GeoDataFrame(
    hdb_demo,
    geometry=gpd.points_from_xy(hdb_demo["longitude"], hdb_demo["latitude"]),
    crs="EPSG:4326",
).to_crs(NAIP_CRS)

print(homes["hdb_demo"].sum(), "lots with homes have a Housing Database demolition")

# %%
#one set of demolition points: all DOB points, plus Housing Database points that aren't the same house
#same house = same building ID (BIN) or within 15 m of a DOB point
hdb_same_bin = hdb_points["bin"].astype(str).isin(dob_points["bin__"].astype(str))
hdb_near_dob = hdb_points.intersects(dob_points.buffer(15).union_all())

hdb_extra = hdb_points[~hdb_same_bin & ~hdb_near_dob]

print(len(hdb_extra), "Housing Database points not already in the DOB points")

# %% [markdown]
# ## 3. Buildings on the co-op lots
# On lots like Breezy Point one BBL covers hundreds of bungalows, so one image per lot can't tell which houses were lost.
# For those lots each building gets its own site instead, using [NYC Building Footprints](https://data.cityofnewyork.us/Housing-Development/Building-Footprints/5zhs-2jue).
# 
# The footprint layer is current, so houses demolished after Sandy and never rebuilt aren't in it. Those houses come in through their demolition points (DOB and Housing Database).
# 
# **Co-op buildings without a demolition are labeled "unknown", not "not lost".** The pilot showed why: many Breezy Point bungalows are bare sand in the 2013 photo but still sit in today's footprint layer with a 1938 build year (rebuilt on the same spot, or never removed). Calling them "not lost" would teach the models the wrong answer.
# 
# **Co-op buildings built in 2012 or later are kept as their own kind, "coop rebuilt".** On Breezy Point a new build year usually means a house rebuilt after Sandy, so these spots are the most likely losses. They are scored at their location, but are also "unknown".

# %%
#downloading footprints for the co-op lots once and saving them
footprints_path = Path("data/labels/footprints_coops.geojson")

coop_bbls = homes.loc[homes["multi_building"], "BBL"]

if not footprints_path.exists():
    bbl_text = ",".join("'" + str(bbl) + "'" for bbl in coop_bbls)
    fp_url = "https://data.cityofnewyork.us/resource/5zhs-2jue.geojson"
    fp_params = {"$where": "base_bbl in (" + bbl_text + ")", "$limit": 50000}
    response = requests.get(fp_url, params=fp_params, timeout=120)
    footprints_path.write_text(response.text)

footprints = gpd.read_file(footprints_path).to_crs(NAIP_CRS)
footprints["construction_year"] = pd.to_numeric(footprints["construction_year"], errors="coerce")

print(len(footprints), "footprints on", len(coop_bbls), "co-op lots")

# %%
#all demolition points together (DOB + the extra Housing Database ones), used to find buildings that already have a demolition
demo_points = pd.concat([dob_points[["geometry"]], hdb_extra[["geometry"]]], ignore_index=True)
demo_bins = pd.concat([dob_points["bin__"].astype(str), hdb_extra["bin"].astype(str)])

#footprint points (a point always inside the building)
fp_points = footprints.set_geometry(footprints.representative_point())

#a building already has a demolition point if it's the same BIN or within 15 m
near_demo = fp_points.intersects(demo_points.buffer(15).union_all())
demo_bin = fp_points["bin"].astype(str).isin(demo_bins)
has_demo = near_demo | demo_bin

#buildings built by 2011 with no demolition = "unknown"
coop_negatives = fp_points[(fp_points["construction_year"] <= 2011) & ~has_demo]

#buildings built 2012 or later with no demolition = "coop rebuilt" (also unknown)
coop_rebuilt = fp_points[(fp_points["construction_year"] > 2011) & ~has_demo]

print(len(coop_negatives), "co-op buildings built by 2011 with no demolition")
print(len(coop_rebuilt), "co-op buildings built 2012 or later with no demolition")
print(footprints["construction_year"].isna().sum(), "co-op buildings with no build year, left out")

# %%
#positives: demolition points that are on a co-op lot
coop_pos_dob = dob_points[dob_points["BBL"].isin(coop_bbls)]
coop_pos_hdb = hdb_extra[hdb_extra["bbl"].isin(coop_bbls)]

print(len(coop_pos_dob), "DOB demolitions and", len(coop_pos_hdb), "extra Housing Database demolitions on co-op lots")

# %% [markdown]
# ## 4. One table of sites
# A site is the center point of one image chip:
# - regular lots: one site per lot, placed inside the lot
# - co-op lots: one site per building

# %%
#regular lots: a point that is always inside the lot (a centroid can fall outside an odd-shaped lot)
lots = homes[~homes["multi_building"]].copy()
lots = lots.set_geometry(lots.representative_point()).to_crs(NAIP_CRS)

lot_sites = gpd.GeoDataFrame({
    "kind": "lot",
    "BBL": lots["BBL"],
    "bin": None,
    "dob": lots["dob_demo"],
    "hdb": lots["hdb_demo"],
    "pluto": lots["pluto_loss"],
}, geometry=lots.geometry, crs=NAIP_CRS)

print(len(lot_sites), "lot sites")

# %%
#co-op buildings: demolished ones (positives), the rest built by 2011 (unknown), and the ones built 2012 or later (unknown)
coop_dob_sites = gpd.GeoDataFrame({
    "kind": "coop building",
    "BBL": coop_pos_dob["BBL"],
    "bin": coop_pos_dob["bin__"],
    "dob": True,
    "hdb": False,
    "pluto": False,
}, geometry=coop_pos_dob.geometry, crs=NAIP_CRS)

coop_hdb_sites = gpd.GeoDataFrame({
    "kind": "coop building",
    "BBL": coop_pos_hdb["bbl"],
    "bin": coop_pos_hdb["bin"].astype(str),
    "dob": False,
    "hdb": True,
    "pluto": False,
}, geometry=coop_pos_hdb.geometry, crs=NAIP_CRS)

coop_neg_sites = gpd.GeoDataFrame({
    "kind": "coop building",
    "BBL": coop_negatives["base_bbl"].astype("int64"),
    "bin": coop_negatives["bin"],
    "dob": False,
    "hdb": False,
    "pluto": False,
}, geometry=coop_negatives.geometry, crs=NAIP_CRS)

coop_rebuilt_sites = gpd.GeoDataFrame({
    "kind": "coop rebuilt",
    "BBL": coop_rebuilt["base_bbl"].astype("int64"),
    "bin": coop_rebuilt["bin"],
    "dob": False,
    "hdb": False,
    "pluto": False,
}, geometry=coop_rebuilt.geometry, crs=NAIP_CRS)

print(len(coop_dob_sites) + len(coop_hdb_sites), "demolished co-op buildings,",
      len(coop_neg_sites), "other co-op buildings,", len(coop_rebuilt_sites), "built 2012 or later")

# %%
#putting all the sites together
sites = pd.concat([lot_sites, coop_dob_sites, coop_hdb_sites, coop_neg_sites, coop_rebuilt_sites], ignore_index=True)

#label: 1 = home lost (DOB demolition, Housing Database demolition or PLUTO unit loss), 0 = not
sites["label"] = (sites["dob"] | sites["hdb"] | sites["pluto"]).astype(int)

#where the label came from
sites["label_source"] = "none"
sites.loc[sites["pluto"], "label_source"] = "pluto"
sites.loc[sites["hdb"], "label_source"] = "hdb"
sites.loc[sites["dob"], "label_source"] = "dob"
sites.loc[sites["dob"] & sites["pluto"], "label_source"] = "dob+pluto"

#co-op buildings without a demolition: we don't know, so they're left out of training and scoring
sites["labeled"] = True
sites.loc[(sites["kind"] != "lot") & (sites["label"] == 0), "labeled"] = False
sites.loc[~sites["labeled"], "label_source"] = "unknown"

print(sites["label_source"].value_counts())
print(sites["kind"].value_counts())

# %%
#adding the lot information from 02 (for co-op buildings this is their whole lot)
lot_info = homes[["BBL", "Address", "Block", "UnitsRes", "UnitsRes_2013", "BldgClass", "NumBldgs", "LotArea",
                  "siz", "landuse_name", "condo", "multi_building", "major_dev", "high_leverage"]]

sites = sites.merge(lot_info, on="BBL", how="left")

#site coordinates, for the chips and for maps later
sites["x"] = sites.geometry.x
sites["y"] = sites.geometry.y

#lat/lon, for the hand-label sheet and web maps
lonlat = sites.geometry.to_crs("EPSG:4326")
sites["lon"] = lonlat.x
sites["lat"] = lonlat.y

#a site ID from the coordinates (in meters), so it stays the same every time the notebook runs
#if two sites sit on the same meter they get _0, _1 on the end
sites["site_id"] = sites["x"].round().astype(int).astype(str) + "_" + sites["y"].round().astype(int).astype(str)
sites["site_id"] = sites["site_id"] + "_" + sites.groupby("site_id").cumcount().astype(str)

print(sites.head())

# %%
#the area to download: all of CD14 plus 100 m, or just the west end for the pilot
qn14 = gpd.read_parquet("data/processed/qn14.parquet").to_crs(NAIP_CRS)

if PILOT:
    area_bounds = (590400, 4489600, 598500, 4493300)
else:
    left, bottom, right, top = qn14.total_bounds
    area_bounds = (int(left) - 100, int(bottom) - 100, int(right) + 100, int(top) + 100)

#keeping only the sites in that area
sites = sites.cx[area_bounds[0]:area_bounds[2], area_bounds[1]:area_bounds[3]].reset_index(drop=True)

print(len(sites), "sites,", sites["label"].sum(), "labeled as lost,", (~sites["labeled"]).sum(), "unknown")

# %%
#grouping sites into 500 m squares for the train/test split
#neighbors look alike and often flooded together, so a square goes all in train or all in test
sites["group"] = (sites["x"] // 500).astype(int).astype(str) + "_" + (sites["y"] // 500).astype(int).astype(str)

print(sites["group"].nunique(), "squares")

# %% [markdown]
# ## 5. NAIP imagery (2011 and 2013)
# From the [Microsoft Planetary Computer NAIP collection](https://planetarycomputer.microsoft.com/dataset/naip): 1 m pixels, 4 bands (red, green, blue, near-infrared), UTM 18N.
# 2011 was flown July to November 2011 and 2013 in June to July 2013, so both are summer photos.
# 
# Only the CD14 area gets read from the 7 tiles per year. Expect about 4 to 6 minutes and 0.5 GB per year for the full district, much less for the pilot.

# %%
#finding the NAIP tiles that cover the area
catalog = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1",
    modifier=planetary_computer.sign_inplace,  #adds a free access token to each file link
)

area_lonlat = gpd.GeoSeries([box(*area_bounds)], crs=NAIP_CRS).to_crs("EPSG:4326").total_bounds.tolist()

items_11 = list(catalog.search(collections=["naip"], bbox=area_lonlat, datetime="2011").items())
items_13 = list(catalog.search(collections=["naip"], bbox=area_lonlat, datetime="2013").items())

hrefs_11 = [item.assets["image"].href for item in items_11]
hrefs_13 = [item.assets["image"].href for item in items_13]

print(len(hrefs_11), "tiles for 2011:", [item.id for item in items_11])
print(len(hrefs_13), "tiles for 2013:", [item.id for item in items_13])

# %%
#reads just the area from the tiles, stitches them together and saves one GeoTIFF
#both years use the same bounds and 1 m pixels, so the 2011 and 2013 pixels line up exactly
#later photos (0.5 or 0.6 m pixels) are resampled to 1 m the same way, so every year lines up
def download_naip(hrefs, out_path, bounds=None):
    if bounds is None:
        bounds = area_bounds
    image, transform = merge(hrefs, bounds=bounds, res=1.0, nodata=0)
    image = image[:4]  #red, green, blue, near-infrared
    profile = {
        "driver": "GTiff", "count": 4, "dtype": "uint8", "crs": NAIP_CRS, "transform": transform,
        "height": image.shape[1], "width": image.shape[2], "nodata": 0,
        "compress": "deflate", "tiled": True, "blockxsize": 512, "blockysize": 512,
    }
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(image)

# %%
#2011, only downloads if the file isn't there yet
naip_11_path = Path(f"data/naip/naip_2011_{RUN}.tif")

if not naip_11_path.exists():
    download_naip(hrefs_11, naip_11_path)

print(naip_11_path, round(naip_11_path.stat().st_size / 1e6), "MB")

# %%
#2013, same thing
naip_13_path = Path(f"data/naip/naip_2013_{RUN}.tif")

if not naip_13_path.exists():
    download_naip(hrefs_13, naip_13_path)

print(naip_13_path, round(naip_13_path.stat().st_size / 1e6), "MB")

# %% [markdown]
# ## 6. Image chips
# One `CHIP_SIZE` x `CHIP_SIZE` chip per site per year, centered on the site. Parts of a chip outside the image are filled with 0 (nodata).

# %%
#cuts one chip centered on x, y (in meters) out of an open image
def cut_chip(src, x, y):
    row, col = src.index(x, y)
    window = Window(col - CHIP_SIZE // 2, row - CHIP_SIZE // 2, CHIP_SIZE, CHIP_SIZE)
    return src.read(window=window, boundless=True, fill_value=0)

# %%
#2011 chips, saved so they only get cut once
#if you change the sites or CHIP_SIZE, delete the chips files in data/cnn so they get cut again
chips_11_path = Path(f"data/cnn/chips_2011_{RUN}_{CHIP_SIZE}.npy")

#the saved chips are only reused if there's one per site (the sites changed, they get cut again)
if chips_11_path.exists() and len(np.load(chips_11_path, mmap_mode="r")) == len(sites):
    chips_11 = np.load(chips_11_path)
else:
    with rasterio.open(naip_11_path) as src:
        chips_11 = np.stack([cut_chip(src, x, y) for x, y in zip(sites["x"], sites["y"])])
    np.save(chips_11_path, chips_11)

#shape is (sites, bands, height, width)
print(chips_11.shape)

# %%
#2013 chips
chips_13_path = Path(f"data/cnn/chips_2013_{RUN}_{CHIP_SIZE}.npy")

#the saved chips are only reused if there's one per site (the sites changed, they get cut again)
if chips_13_path.exists() and len(np.load(chips_13_path, mmap_mode="r")) == len(sites):
    chips_13 = np.load(chips_13_path)
else:
    with rasterio.open(naip_13_path) as src:
        chips_13 = np.stack([cut_chip(src, x, y) for x, y in zip(sites["x"], sites["y"])])
    np.save(chips_13_path, chips_13)

print(chips_13.shape)

# %%
#share of each chip with no data (all 4 bands are 0)
sites["nodata_11"] = (chips_11.sum(axis=1) == 0).mean(axis=(1, 2))
sites["nodata_13"] = (chips_13.sum(axis=1) == 0).mean(axis=(1, 2))

#dropping chips that are more than 20% empty in either year
keep = ((sites["nodata_11"] < 0.2) & (sites["nodata_13"] < 0.2)).to_numpy()

sites = sites[keep].reset_index(drop=True)
chips_11 = chips_11[keep]
chips_13 = chips_13[keep]

print(len(sites), "sites kept,", (~keep).sum(), "dropped for missing data")

# %%
#saving the site table (one row per chip) for checking later
sites.to_parquet(f"data/cnn/sites_{RUN}.parquet")

# %%
#shows 2011 next to 2013 for a few sites (first 3 bands = true color)
def show_pairs(rows, title, out_path=None):
    fig, axes = plt.subplots(2, len(rows), figsize=(2 * len(rows), 4.4))
    for i, row in enumerate(rows):
        axes[0, i].imshow(chips_11[row, :3].transpose(1, 2, 0))
        axes[1, i].imshow(chips_13[row, :3].transpose(1, 2, 0))
        axes[0, i].set_title(f"{sites.loc[row, 'label_source']}\n{sites.loc[row, 'BBL']}", fontsize=7)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0, 0].set_ylabel("2011")
    axes[1, 0].set_ylabel("2013")
    fig.suptitle(title)
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150)
    plt.show()

# %%
#a look at 8 labeled sites, to check the chips line up and the labels make sense
lost_rows = sites.index[sites["label"] == 1][:8]

show_pairs(lost_rows, "Sites labeled as lost (top 2011, bottom 2013)")

# %% [markdown]
# ## 7. ResNet18 features (CPU)
# ResNet18 is a small CNN pretrained on ImageNet photos. With its last layer removed it turns each chip into 512 numbers describing what's in it.
# It only takes 3 bands, so it gets red, green and blue. Near-infrared is used separately in the simple features below.

# %%
#loading ResNet18 with ImageNet weights (about 45 MB, downloaded once)
resnet = resnet18(weights=ResNet18_Weights.DEFAULT)

#removing the last layer so it gives 512 numbers instead of 1000 ImageNet classes
resnet.fc = nn.Identity()

#evaluation mode and frozen: we only use it, we don't train it
resnet.eval()
resnet.requires_grad_(False)
resnet.to(device)

# %%
#ImageNet color averages that ResNet18 expects
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

#runs chips through ResNet18 a batch at a time so memory stays small
def embed(chips):
    outputs = []
    with torch.no_grad():
        for start in range(0, len(chips), BATCH_SIZE):
            batch = torch.from_numpy(chips[start:start + BATCH_SIZE, :3]).float() / 255
            batch = F.interpolate(batch, size=MODEL_SIZE, mode="bilinear", align_corners=False)
            batch = (batch - IMAGENET_MEAN) / IMAGENET_STD
            outputs.append(resnet(batch.to(device)).numpy())
    return np.concatenate(outputs)

# %%
#2011 features, saved so they only get computed once
emb_11_path = Path(f"data/cnn/emb_2011_{RUN}_{CHIP_SIZE}.npy")

if emb_11_path.exists() and len(np.load(emb_11_path)) == len(sites):
    emb_11 = np.load(emb_11_path)
else:
    emb_11 = embed(chips_11)
    np.save(emb_11_path, emb_11)

print(emb_11.shape)

# %%
#2013 features
emb_13_path = Path(f"data/cnn/emb_2013_{RUN}_{CHIP_SIZE}.npy")

if emb_13_path.exists() and len(np.load(emb_13_path)) == len(sites):
    emb_13 = np.load(emb_13_path)
else:
    emb_13 = embed(chips_13)
    np.save(emb_13_path, emb_13)

print(emb_13.shape)

# %%
#simple features from the middle 16 x 16 m of each chip (where the house is)
#average of each band, plus NDVI (plant cover) and how varied the brightness is
def band_features(chips):
    middle = chips[:, :, CHIP_SIZE // 2 - 8:CHIP_SIZE // 2 + 8, CHIP_SIZE // 2 - 8:CHIP_SIZE // 2 + 8].astype("float32")
    red, green, blue, nir = middle[:, 0], middle[:, 1], middle[:, 2], middle[:, 3]
    ndvi = (nir - red) / (nir + red + 1)
    brightness = (red + green + blue) / 3
    return np.column_stack([
        red.mean(axis=(1, 2)), green.mean(axis=(1, 2)), blue.mean(axis=(1, 2)), nir.mean(axis=(1, 2)),
        ndvi.mean(axis=(1, 2)), brightness.std(axis=(1, 2)),
    ])

simple_11 = band_features(chips_11)
simple_13 = band_features(chips_13)

print(simple_11.shape)

# %%
#change features: how the features moved from 2011 to 2013
emb_diff = emb_13 - emb_11
emb_absdiff = np.abs(emb_diff)

X_simple = np.hstack([simple_11, simple_13, simple_13 - simple_11])
X_all = np.hstack([emb_diff, emb_absdiff, X_simple])

print("simple features:", X_simple.shape)
print("all features:", X_all.shape)

# %% [markdown]
# ## 8. Which sites changed the most?
# Before any training: how different does each site look in 2013 vs 2011 (cosine distance between the two ResNet18 feature sets)?
# The top sites that aren't labeled are worth a look. They're either homes the labels missed, or false alarms like blue tarps, sand, construction or shadows.

# %%
#cosine distance: 0 = looks the same, bigger = looks more different
cosine = (emb_11 * emb_13).sum(axis=1) / (np.linalg.norm(emb_11, axis=1) * np.linalg.norm(emb_13, axis=1))
sites["change_score"] = 1 - cosine

#how much do lost, not lost and unknown sites change?
print(sites.groupby("label_source")["change_score"].describe()[["count", "mean", "50%", "max"]])

# %%
#the 10 most changed sites
top_changed = sites.sort_values("change_score", ascending=False).head(10)

print(top_changed[["BBL", "Address", "kind", "label_source", "change_score"]])

show_pairs(top_changed.index, "Most changed sites (top 2011, bottom 2013)", f"charts/cnn_top_changed_{RUN}.png")

# %% [markdown]
# ## 9. Hand-label sample
# The change score has no units, so a cut-off for "lost" has to come from real labels.
# This draws a sample that covers the whole range of change scores, so the labels can say how often a site at each score is really gone:
# - **co-op sites** (all kinds): split into 10 equal groups by change score (deciles), 20 random sites from each = 200
# - **regular lots**: 30 random + the 30 most changed = 60
# 
# **How to label:** open `data/labels/hand_labels_full.csv` and fill in `label_hand` for each row with one of:
# `gone` (house removed, bare ground or sand in the after photo), `damaged` (still there but clearly damaged, missing roof or debris), `standing` (looks the same), `unclear`.
# Label from the **NYS sheets** made in section 9b (`charts/labeling/nys_sheet_XX.png`, 2012 on top, 2014 below), which are about 6 times sharper than NAIP. The NAIP sheets (`charts/labeling/sheet_XX.png`, 2011 / 2013) show what the change score actually sees, so they are useful as a second look. You can also load the `hand_label_sample` layer in `data/labels/hand_labels_full.gpkg` in QGIS over the NYS photos (Layer > Add Layer > ArcGIS REST Server, `https://orthos.its.ny.gov/arcgis/rest/services/wms`, then `2012` and `2014`).
# 
# The file is only created once, so labels already filled in are never overwritten.

# %%
#which decile of change score each co-op site is in (0 = least changed, 9 = most changed)
coop_mask = sites["kind"] != "lot"

sites["decile"] = np.nan
sites.loc[coop_mask, "decile"] = pd.qcut(sites.loc[coop_mask, "change_score"], 10, labels=False)

print(sites.loc[coop_mask].groupby("decile")["change_score"].agg(["count", "min", "max"]))

# %%
#drawing the sample, only if there isn't one yet
hand_path = Path(f"data/labels/hand_labels_{RUN}.csv")

if not hand_path.exists():
    #20 co-op sites from each decile
    coop_sample = sites[coop_mask].groupby("decile").sample(n=20, random_state=SEED)

    #regular lots: the 30 most changed, then 30 random from the rest
    lot_rows = sites[~coop_mask]
    lot_top = lot_rows.sort_values("change_score", ascending=False).head(30)
    lot_random = lot_rows.drop(lot_top.index).sample(n=30, random_state=SEED)

    sample = pd.concat([coop_sample, lot_top, lot_random])
    sample = sample[["site_id", "kind", "BBL", "Address", "label_source", "change_score", "decile", "lon", "lat"]].copy()
    sample["label_hand"] = ""
    sample["notes"] = ""

    sample.to_csv(hand_path, index=False)

#reading label_hand and notes as text (an empty column would otherwise load as numbers)
hand = pd.read_csv(hand_path, dtype={"label_hand": str, "notes": str})

print(len(hand), "sites in the hand-label sample")
print(hand["kind"].value_counts())

# %%
#the sample as points for QGIS
hand_points = gpd.GeoDataFrame(hand, geometry=gpd.points_from_xy(hand["lon"], hand["lat"]), crs="EPSG:4326").to_crs(NAIP_CRS)
hand_points.to_file(f"data/labels/hand_labels_{RUN}.gpkg", layer="hand_label_sample", driver="GPKG")

# %%
#sheets of 20 sites each for labeling: 2011 on top, 2013 below, red + = the site
def contact_sheet(rows, out_path, per_row=5):
    n_rows = int(np.ceil(len(rows) / per_row))
    fig, axes = plt.subplots(n_rows * 2, per_row, figsize=(per_row * 2.2, n_rows * 4.6))
    for ax in axes.ravel():
        ax.axis("off")
    for i, row in enumerate(rows):
        r = (i // per_row) * 2
        c = i % per_row
        axes[r, c].imshow(chips_11[row, :3].transpose(1, 2, 0))
        axes[r + 1, c].imshow(chips_13[row, :3].transpose(1, 2, 0))
        axes[r, c].plot(CHIP_SIZE / 2, CHIP_SIZE / 2, "r+", markersize=8)
        axes[r + 1, c].plot(CHIP_SIZE / 2, CHIP_SIZE / 2, "r+", markersize=8)
        axes[r, c].set_title(sites.loc[row, "site_id"], fontsize=7)
    fig.suptitle("top: 2011, bottom: 2013")
    #leaving the top 3% of the page for the title so it doesn't cover the site ids
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=130)
    plt.close(fig)

# %%
#making the sheets in the same order as the csv, 20 sites per sheet
hand_rows = sites.reset_index().set_index("site_id").loc[hand["site_id"], "index"].to_numpy()

sheet_starts = range(0, len(hand_rows), 20)
for sheet_number, start in enumerate(sheet_starts, start=1):
    contact_sheet(hand_rows[start:start + 20], f"charts/labeling/sheet_{sheet_number:02d}.png")

print(len(sheet_starts), "sheets saved in charts/labeling/")

# %% [markdown]
# ## 9b. Clearer photos for labeling: NYS 2012 and 2014 (6 inch)
# NAIP pixels are 1 m, so a Breezy Point bungalow is only about 6 x 10 pixels. New York State's orthophotos for NYC have 6 inch (about 15 cm) pixels, so decks, cars and bare foundations are easy to see.
# - **2012** was flown in spring 2012, before the storm (it stands in for NAIP 2011)
# - **2014** was flown in spring 2014, after the storm. There is no NYS flight over NYC in 2013.
# 
# **Timing:** the 2014 photo is about 9 months after the 2013 NAIP photo, so:
# - a house torn down between June 2013 and spring 2014 will look `gone` in the NYS sheet but unchanged to the change score. That lowers the measured recall a little, so these labels give a cautious accuracy number
# - very little was rebuilt by then (the Housing Database has 94 new Breezy Point houses finished by 2015). If the 2014 house is clearly a new one (different shape, fresh roof, construction), label it `gone` and write `rebuilt by 2014` in `notes`
# 
# The photos come from the NYS ITS orthoimagery service (free, credit "NYS ITS Geospatial Services"). One small image is downloaded per site and saved in `data/nys/`, so this only downloads once.

# %%
#downloads one NYS photo chip centered on x, y (UTM meters), only if it isn't saved yet
def fetch_nys_chip(year, x, y, out_path):
    if out_path.exists():
        return

    half = HIRES_METERS / 2
    url = f"https://orthos.its.ny.gov/arcgis/rest/services/wms/{year}/MapServer/export"
    params = {
        "bbox": f"{x - half},{y - half},{x + half},{y + half}",
        "bboxSR": 26918,    #the box is in UTM 18N, same as NAIP_CRS
        "imageSR": 26918,   #and the image comes back in UTM 18N too, so north is up and 1 pixel = 15 cm
        "size": f"{HIRES_PX},{HIRES_PX}",
        "format": "png24",
        "f": "image",
    }

    #the server sometimes times out, so up to 3 tries
    for attempt in range(3):
        try:
            response = requests.get(url, params=params, timeout=60)
            if response.ok and response.headers.get("Content-Type", "").startswith("image"):
                out_path.write_bytes(response.content)
                return
        except requests.RequestException:
            pass
        time.sleep(2)

    print("could not download", year, out_path.name)

# %%
#reads a saved chip as a picture array (height, width, 3), a missing chip comes back white
def read_nys_chip(path):
    if not path.exists():
        return np.full((HIRES_PX, HIRES_PX, 3), 255, dtype=np.uint8)
    return np.array(Image.open(path).convert("RGB"))

# %%
#the x, y of each hand-label site, in the same order as the csv
hand_xy = sites.loc[hand_rows, ["site_id", "x", "y"]].reset_index(drop=True)

print(len(hand_xy), "sites, same order as the csv:", (hand_xy["site_id"] == hand["site_id"]).all())

# %%
#2012 photo for every hand-label site (about 260 small downloads the first time)
for site_id, x, y in zip(hand_xy["site_id"], hand_xy["x"], hand_xy["y"]):
    fetch_nys_chip(2012, x, y, Path(f"data/nys/2012/{site_id}.png"))

print(len(list(Path("data/nys/2012").glob("*.png"))), "2012 chips saved")

# %%
#2014 photo, same sites
for site_id, x, y in zip(hand_xy["site_id"], hand_xy["x"], hand_xy["y"]):
    fetch_nys_chip(2014, x, y, Path(f"data/nys/2014/{site_id}.png"))

print(len(list(Path("data/nys/2014").glob("*.png"))), "2014 chips saved")

# %%
#checking for chips with no photo (all white means the server had no picture there)
blank_2012 = 0
blank_2014 = 0
for site_id in hand_xy["site_id"]:
    if read_nys_chip(Path(f"data/nys/2012/{site_id}.png")).min() > 250:
        blank_2012 = blank_2012 + 1
    if read_nys_chip(Path(f"data/nys/2014/{site_id}.png")).min() > 250:
        blank_2014 = blank_2014 + 1

print("blank chips: 2012 =", blank_2012, " 2014 =", blank_2014)

# %%
#same layout as the NAIP sheets: 2012 on top, 2014 below, red + = the site
def nys_contact_sheet(site_ids, out_path, per_row=5):
    n_rows = int(np.ceil(len(site_ids) / per_row))
    fig, axes = plt.subplots(n_rows * 2, per_row, figsize=(per_row * 2.6, n_rows * 5.4))
    for ax in axes.ravel():
        ax.axis("off")
    for i, site_id in enumerate(site_ids):
        r = (i // per_row) * 2
        c = i % per_row
        axes[r, c].imshow(read_nys_chip(Path(f"data/nys/2012/{site_id}.png")))
        axes[r + 1, c].imshow(read_nys_chip(Path(f"data/nys/2014/{site_id}.png")))
        axes[r, c].plot(HIRES_PX / 2, HIRES_PX / 2, "r+", markersize=10)
        axes[r + 1, c].plot(HIRES_PX / 2, HIRES_PX / 2, "r+", markersize=10)
        axes[r, c].set_title(site_id, fontsize=7)
    fig.suptitle("NYS orthophotos, top: spring 2012, bottom: spring 2014")
    #leaving the top 3% of the page for the title so it doesn't cover the site ids
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=130)
    plt.close(fig)

# %%
#20 sites per sheet, in the same order as the csv (sheet 1 = rows 1-20, sheet 2 = rows 21-40, ...)
hand_ids = hand_xy["site_id"].to_list()

nys_sheet_starts = range(0, len(hand_ids), 20)
for sheet_number, start in enumerate(nys_sheet_starts, start=1):
    nys_contact_sheet(hand_ids[start:start + 20], f"charts/labeling/nys_sheet_{sheet_number:02d}.png")

print(len(nys_sheet_starts), "NYS sheets saved in charts/labeling/")

# %% [markdown]
# ## 10. Cut-off and accuracy
# **With hand labels** (100 or more co-op sites labeled): each labeled site stands for all the sites in its decile, so the accuracy numbers are weighted back to the full set of co-op buildings.
# For each possible cut-off: **precision** = of the sites flagged, how many are really gone, **recall** = of the gone sites, how many get flagged. The cut-off with the best balance (F1) is kept.
# 
# **Without hand labels yet:** a provisional cut-off is used, the 95th percentile of the change score among ordinary lots with no demolition. It flags a co-op building only if it changed more than 95% of ordinary lots did. This is a label-free placeholder, and its accuracy can't be measured until the sample is labeled.

# %%
#reading the labels, only gone / damaged / standing count (unclear and blank are left out)
hand["label_hand"] = hand["label_hand"].fillna("").astype(str).str.strip().str.lower()
hand_done = hand[hand["label_hand"].isin(["gone", "damaged", "standing"])].copy()

hand_done_coop = hand_done[hand_done["kind"] != "lot"]
HAVE_LABELS = len(hand_done_coop) >= 100

print(len(hand_done), "sites labeled,", len(hand_done_coop), "of them co-op sites")
print("using hand labels:", HAVE_LABELS)

# %%
#provisional cut-off: 95th percentile among ordinary lots with no demolition
ordinary = sites[(sites["kind"] == "lot") & (sites["label"] == 0)]

provisional_cutoff = ordinary["change_score"].quantile(0.95)

#how the count of flagged Breezy Point buildings depends on the percentile used
breezy_mask = sites["BBL"].isin(BREEZY) & (sites["kind"] != "lot")

print("90th:", round(ordinary["change_score"].quantile(0.90), 3), "->", (sites.loc[breezy_mask, "change_score"] >= ordinary["change_score"].quantile(0.90)).sum(), "Breezy buildings flagged")
print("95th:", round(provisional_cutoff, 3), "->", (sites.loc[breezy_mask, "change_score"] >= provisional_cutoff).sum(), "Breezy buildings flagged")
print("99th:", round(ordinary["change_score"].quantile(0.99), 3), "->", (sites.loc[breezy_mask, "change_score"] >= ordinary["change_score"].quantile(0.99)).sum(), "Breezy buildings flagged")
print(breezy_mask.sum(), "Breezy Point buildings checked")

# %%
#with hand labels: weighted precision and recall for a range of cut-offs
if HAVE_LABELS:
    #how many co-op sites are in each decile, and how many of them were labeled
    decile_size = sites[coop_mask].groupby("decile").size()
    decile_labeled = hand_done_coop.groupby("decile").size()

    #each labeled site's weight = sites in its decile / labeled sites in its decile
    hand_done_coop = hand_done_coop.copy()
    hand_done_coop["weight"] = hand_done_coop["decile"].map(decile_size / decile_labeled)
    hand_done_coop["gone"] = hand_done_coop["label_hand"] == "gone"

    cutoff_rows = []
    for cutoff in np.arange(0.15, 0.60, 0.01):
        flagged = hand_done_coop["change_score"] >= cutoff
        tp = hand_done_coop.loc[flagged & hand_done_coop["gone"], "weight"].sum()
        fp = hand_done_coop.loc[flagged & ~hand_done_coop["gone"], "weight"].sum()
        fn = hand_done_coop.loc[~flagged & hand_done_coop["gone"], "weight"].sum()
        precision = tp / (tp + fp) if tp + fp > 0 else np.nan
        recall = tp / (tp + fn) if tp + fn > 0 else np.nan
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else np.nan
        cutoff_rows.append({"cutoff": round(cutoff, 2), "precision": precision, "recall": recall, "f1": f1})

    cutoff_table = pd.DataFrame(cutoff_rows).round(3)
    cutoff_table.to_csv("data/tables/ext_imagery_cutoffs.csv", index=False)

    best_row = cutoff_table.loc[cutoff_table["f1"].idxmax()]
    CUTOFF = best_row["cutoff"]
    CUTOFF_SOURCE = "hand labels (best F1)"
    print(best_row)
else:
    CUTOFF = provisional_cutoff
    CUTOFF_SOURCE = "provisional: 95th percentile of ordinary lots (not yet checked against hand labels)"

print("cut-off:", round(CUTOFF, 3), "-", CUTOFF_SOURCE)

# %%
#flagging every site above the cut-off
sites["flagged"] = sites["change_score"] >= CUTOFF

print(sites.groupby("kind")["flagged"].agg(["sum", "mean"]).round(3))

# %% [markdown]
# ## 11. Breezy Point: how many buildings were lost?
# - **Flagged count**: Breezy Point buildings above the cut-off.
# - **Estimate from hand labels** (only once labeled): for each decile, the share of labeled sites that are `gone` × the number of Breezy Point sites in that decile, added up. The 95% range comes from the sample size in each decile.
# 
# The other sources for the same lots, side by side: DOB home demolition filings, and the Housing Database's completed demolitions and new houses.

# %%
#Breezy Point co-op buildings and how many are flagged
breezy_sites = sites[breezy_mask].copy()

breezy_flagged = breezy_sites["flagged"].sum()

print(len(breezy_sites), "Breezy Point buildings,", breezy_flagged, "flagged as changed")
print(breezy_sites.groupby("kind")["flagged"].agg(["count", "sum"]))

# %%
#stratified estimate of gone buildings (needs hand labels)
if HAVE_LABELS:
    #share gone in each decile, from the labeled sample
    share_gone = hand_done_coop.groupby("decile")["gone"].mean()
    n_labeled = hand_done_coop.groupby("decile").size()

    #Breezy Point sites in each decile
    breezy_per_decile = breezy_sites.groupby("decile").size()

    estimate = (breezy_per_decile * share_gone).sum()

    #95% range: binomial variance in each decile, added up
    variance = (breezy_per_decile ** 2 * share_gone * (1 - share_gone) / n_labeled).sum()
    estimate_low = estimate - 1.96 * np.sqrt(variance)
    estimate_high = estimate + 1.96 * np.sqrt(variance)

    print("estimated gone:", round(estimate), "(95% range", round(estimate_low), "to", round(estimate_high), ")")
else:
    estimate = np.nan
    estimate_low = np.nan
    estimate_high = np.nan
    print("no estimate yet: fill in the hand labels and re-run")

# %%
#the other sources for the Breezy Point lots
#DOB: home demolitions (dwelling units > 0), permit issued or signed off, filed from Sandy to the photo and to the end of 2014
dob_homes = dob[pd.to_numeric(dob["existing_dwelling_units"], errors="coerce") > 0].copy()
dob_homes = dob_homes[dob_homes["job_status"].isin(["R", "Q", "X"])]
dob_homes["BBL"] = 4_000_000_000 + dob_homes["block"].astype(int) * 10_000 + dob_homes["lot"].astype(int)
dob_homes = dob_homes[dob_homes["BBL"].isin(BREEZY)].drop_duplicates("job__")

#filings in each window
to_photo = (dob_homes["filed"] >= "2012-10-29") & (dob_homes["filed"] <= PHOTO_2013)
to_2014 = (dob_homes["filed"] >= "2012-10-29") & (dob_homes["filed"] <= "2014-12-31")

dob_to_photo = to_photo.sum()
dob_to_2014 = to_2014.sum()

#homes on those filings (the number 02 uses), each co-op filing is one house so these should match the filing counts
dob_units = pd.to_numeric(dob_homes["existing_dwelling_units"], errors="coerce")
dob_homes_to_photo = dob_units[to_photo].sum()
dob_homes_to_2014 = dob_units[to_2014].sum()

#Housing Database: completed jobs on the Breezy Point lots since 2013
hdb_breezy = hdb[hdb["bbl"].isin(BREEZY) & (hdb["job_status"] == "5. Completed Construction") & (hdb["datecomplt"] >= "2013-01-01")]

hdb_breezy_demo = (hdb_breezy["job_type"] == "Demolition").sum()
hdb_breezy_new = (hdb_breezy["job_type"] == "New Building").sum()

print("DOB filings:", dob_to_photo, "to the photo,", dob_to_2014, "to 2014")
print("DOB homes on them:", dob_homes_to_photo, "to the photo,", dob_homes_to_2014, "to 2014")
print("Housing Database:", hdb_breezy_demo, "demolitions,", hdb_breezy_new, "new houses")

# %%
#one table with every source
imagery_breezy = pd.DataFrame({
    "buildings / homes": [
        len(breezy_sites),
        breezy_flagged,
        estimate,
        estimate_low,
        estimate_high,
        dob_to_photo,
        dob_homes_to_photo,
        dob_to_2014,
        dob_homes_to_2014,
        hdb_breezy_demo,
        hdb_breezy_new,
        p11[p11["BBL"].isin(BREEZY)]["UnitsRes"].sum(),
        p13[p13["BBL"].isin(BREEZY)]["UnitsRes"].sum(),
    ]
}, index = [
    "Imagery: Breezy Point buildings checked",
    "Imagery: flagged as changed 2011-13 (cut-off " + str(round(CUTOFF, 3)) + ", " + CUTOFF_SOURCE + ")",
    "Imagery: estimated gone, from hand labels",
    "Imagery: estimated gone, low (95%)",
    "Imagery: estimated gone, high (95%)",
    "DOB: demolition filings (jobs), Oct 2012 - Jun 2013",
    "DOB: homes on those filings, Oct 2012 - Jun 2013",
    "DOB: demolition filings (jobs), Oct 2012 - Dec 2014",
    "DOB: homes on those filings, Oct 2012 - Dec 2014",
    "Housing Database: completed demolitions since 2013",
    "Housing Database: completed new houses since 2013",
    "PLUTO 2011: units on the 3 co-op lots",
    "PLUTO 2013: units on the 3 co-op lots",
])

imagery_breezy.to_csv("data/tables/ext_imagery_breezy.csv")

imagery_breezy

# %% [markdown]
# ## 12. Do 02's cleared lots look cleared?
# 02 lists lots cleared after the storm (PLUTO shows the building gone by 2013, or a DOB home demolition by 2014). If that list is right, those lots should have higher change scores than other lots.
# The DOB demolitions filed after the photo date may still show a standing house in 2013, so the PLUTO-cleared lots are the cleaner test.

# %%
#cleared lots from 02 (saved in the QGIS GeoPackage)
cleared = gpd.read_file("data/map_data/lot_change.gpkg", layer="cleared_lots_2011")

lot_scores = sites[sites["kind"] == "lot"].copy()
lot_scores["cleared_pluto"] = lot_scores["BBL"].isin(cleared.loc[cleared["pluto_cleared"] == 1, "BBL"])
lot_scores["cleared_dob"] = lot_scores["BBL"].isin(cleared.loc[cleared["dob_demo"] == 1, "BBL"])

print(len(cleared), "cleared lots in 02:", cleared["pluto_cleared"].sum(), "PLUTO-cleared,", cleared["dob_demo"].sum(), "DOB demolition")
print(lot_scores["cleared_pluto"].sum(), "PLUTO-cleared lots and", lot_scores["cleared_dob"].sum(), "DOB-demolition lots have a lot site here")

# %%
#why the rest of 02's cleared lots have no lot site here
cleared_no_site = cleared[~cleared["BBL"].isin(lot_scores["BBL"])].copy()

#04 only checks lots that had homes in 2011 (02 also counts cleared stores, garages and sheds)
no_homes = cleared_no_site["UnitsRes_2011"] == 0

#co-op and multi-building lots are checked building by building instead of as one lot
building_sites = cleared_no_site["BBL"].isin(sites.loc[sites["kind"] != "lot", "BBL"])

print(len(cleared_no_site), "cleared lots with no lot site")
print(no_homes.sum(), "had no homes in 2011")
print((~no_homes & building_sites).sum(), "are co-op or multi-building lots (checked by building)")
print((~no_homes & ~building_sites).sum(), "other (should be 0)")

# %%
#change score and share flagged for each group
cleared_check = pd.DataFrame({
    "PLUTO cleared by 2013": lot_scores[lot_scores["cleared_pluto"]]["change_score"].describe()[["count", "50%", "mean"]],
    "DOB demolition by 2014": lot_scores[lot_scores["cleared_dob"]]["change_score"].describe()[["count", "50%", "mean"]],
    "all other lots": lot_scores[~lot_scores["cleared_pluto"] & ~lot_scores["cleared_dob"]]["change_score"].describe()[["count", "50%", "mean"]],
}).T

cleared_check["share flagged"] = [
    lot_scores[lot_scores["cleared_pluto"]]["flagged"].mean(),
    lot_scores[lot_scores["cleared_dob"]]["flagged"].mean(),
    lot_scores[~lot_scores["cleared_pluto"] & ~lot_scores["cleared_dob"]]["flagged"].mean(),
]

cleared_check = cleared_check.round(3)
cleared_check.to_csv("data/tables/ext_imagery_cleared_lots.csv")

cleared_check

# %% [markdown]
# ## 13. Rebuilding in later photos (Breezy Point)
# The same Breezy Point sites in the 2015, 2017, 2019 and 2022 NAIP photos. For a site that was flagged as changed in 2013 (probably bare sand), a big change **from 2013** to a later year means something was built on it.
# 
# The later photos were taken in different months and at 0.5-0.6 m pixels (resampled to 1 m), so every photo looks a little different. To account for that, "rebuilt" means a site changed more from 2013 than 95% of the **unflagged** Breezy Point sites did in the same year.
# This is a rough indicator, to compare with the Housing Database's new houses by year.

# %%
#the area around the Breezy Point sites, plus 100 m
left, bottom, right, top = breezy_sites.total_bounds
breezy_bounds = (int(left) - 100, int(bottom) - 100, int(right) + 100, int(top) + 100)

breezy_rows = breezy_sites.index.to_numpy()

print(breezy_bounds, len(breezy_rows), "sites")

# %%
#for one later year: find the tiles, download the Breezy Point area once, cut chips, run ResNet18
#returns the 512 numbers for each Breezy Point site
def later_year_embeddings(year):
    tif_path = Path(f"data/naip/naip_{year}_breezy.tif")
    if not tif_path.exists():
        bbox = gpd.GeoSeries([box(*breezy_bounds)], crs=NAIP_CRS).to_crs("EPSG:4326").total_bounds.tolist()
        items = list(catalog.search(collections=["naip"], bbox=bbox, datetime=year).items())
        download_naip([item.assets["image"].href for item in items], tif_path, bounds=breezy_bounds)

    emb_path = Path(f"data/cnn/emb_{year}_breezy_{RUN}_{CHIP_SIZE}.npy")
    if emb_path.exists() and len(np.load(emb_path)) == len(breezy_rows):
        return np.load(emb_path)

    with rasterio.open(tif_path) as src:
        chips = np.stack([cut_chip(src, x, y) for x, y in zip(breezy_sites["x"], breezy_sites["y"])])
    np.save(f"data/cnn/chips_{year}_breezy_{RUN}_{CHIP_SIZE}.npy", chips)

    emb = embed(chips)
    np.save(emb_path, emb)
    return emb

# %%
#cosine distance between two sets of 512 numbers (0 = looks the same)
def cosine_distance(a, b):
    return 1 - (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))

# %%
#each later year, written out one at a time (the first run downloads about 50-100 MB per year)
emb_2015 = later_year_embeddings("2015")
emb_2017 = later_year_embeddings("2017")
emb_2019 = later_year_embeddings("2019")
emb_2022 = later_year_embeddings("2022")

print(emb_2015.shape, emb_2017.shape, emb_2019.shape, emb_2022.shape)

# %%
#how much each Breezy Point site changed from 2013 to each later year
emb_13_breezy = emb_13[breezy_rows]

breezy_sites["change_13_15"] = cosine_distance(emb_13_breezy, emb_2015)
breezy_sites["change_13_17"] = cosine_distance(emb_13_breezy, emb_2017)
breezy_sites["change_13_19"] = cosine_distance(emb_13_breezy, emb_2019)
breezy_sites["change_13_22"] = cosine_distance(emb_13_breezy, emb_2022)

# %%
#"rebuilt by that year": a flagged site that changed more from 2013 than 95% of unflagged sites did that year
not_flagged = ~breezy_sites["flagged"]

breezy_sites["rebuilt_2015"] = breezy_sites["flagged"] & (breezy_sites["change_13_15"] > breezy_sites.loc[not_flagged, "change_13_15"].quantile(0.95))
breezy_sites["rebuilt_2017"] = breezy_sites["flagged"] & (breezy_sites["change_13_17"] > breezy_sites.loc[not_flagged, "change_13_17"].quantile(0.95))
breezy_sites["rebuilt_2019"] = breezy_sites["flagged"] & (breezy_sites["change_13_19"] > breezy_sites.loc[not_flagged, "change_13_19"].quantile(0.95))
breezy_sites["rebuilt_2022"] = breezy_sites["flagged"] & (breezy_sites["change_13_22"] > breezy_sites.loc[not_flagged, "change_13_22"].quantile(0.95))

# %%
#new houses completed on the Breezy Point lots by each photo year, from the Housing Database
hdb_new_breezy = hdb_breezy[hdb_breezy["job_type"] == "New Building"]

rebuild_by_year = pd.DataFrame({
    "flagged in 2013, changed again by this year": [
        breezy_sites["rebuilt_2015"].sum(),
        breezy_sites["rebuilt_2017"].sum(),
        breezy_sites["rebuilt_2019"].sum(),
        breezy_sites["rebuilt_2022"].sum(),
    ],
    "Housing Database new houses completed by this year": [
        (hdb_new_breezy["datecomplt"] < "2015-07-01").sum(),
        (hdb_new_breezy["datecomplt"] < "2017-09-01").sum(),
        (hdb_new_breezy["datecomplt"] < "2019-09-01").sum(),
        (hdb_new_breezy["datecomplt"] < "2022-08-01").sum(),
    ],
}, index = ["2015", "2017", "2019", "2022"])

rebuild_by_year["share of 2013-flagged sites"] = (rebuild_by_year["flagged in 2013, changed again by this year"] / breezy_flagged).round(3)

rebuild_by_year.to_csv("data/tables/ext_imagery_rebuild_by_year.csv")

rebuild_by_year

# %% [markdown]
# ## 14. Saving for the deliverable
# - `data/map_data/imagery_breezy.gpkg`, layer `breezy_imagery_sites`: one point per Breezy Point building with its change score, flag, hand label (if any) and rebuild flags. It is a separate file because 02 rewrites `lot_change.gpkg` every time it runs.
# - `charts/cnn_breezy_before_after.png`: 2011 / 2013 / 2022 for 10 sites. Hand-labeled `gone` sites if there are enough, otherwise the most changed flagged sites.

# %%
#adding the hand labels to the Breezy Point sites
breezy_out = breezy_sites.merge(hand[["site_id", "label_hand", "notes"]], on="site_id", how="left")

breezy_out = breezy_out[["site_id", "kind", "BBL", "bin", "label_source", "change_score", "decile", "flagged",
                         "label_hand", "notes", "change_13_15", "change_13_17", "change_13_19", "change_13_22",
                         "rebuilt_2015", "rebuilt_2017", "rebuilt_2019", "rebuilt_2022", "geometry"]]
breezy_out = gpd.GeoDataFrame(breezy_out, geometry="geometry", crs=NAIP_CRS).to_crs("EPSG:2263")
breezy_out["bin"] = breezy_out["bin"].astype(str)

breezy_out.to_file("data/map_data/imagery_breezy.gpkg", layer="breezy_imagery_sites", driver="GPKG")

print(len(breezy_out), "Breezy Point sites saved")

# %%
#picking 10 sites for the figure
gone_ids = hand.loc[hand["label_hand"] == "gone", "site_id"]
gone_breezy = breezy_sites[breezy_sites["site_id"].isin(gone_ids)]

if len(gone_breezy) >= 10:
    figure_sites = gone_breezy.sort_values("change_score", ascending=False).head(10)
    figure_title = "Breezy Point houses hand-labeled as gone"
else:
    figure_sites = breezy_sites[breezy_sites["flagged"]].sort_values("change_score", ascending=False).head(10)
    figure_title = "Breezy Point: most changed buildings (not yet hand-checked)"

#positions of those sites in the later-year arrays
figure_positions = [breezy_sites.index.get_loc(i) for i in figure_sites.index]
chips_2022 = np.load(f"data/cnn/chips_2022_breezy_{RUN}_{CHIP_SIZE}.npy")

# %%
#2011 / 2013 / 2022 for each site
fig, axes = plt.subplots(3, 10, figsize=(20, 6.6))

for i, (row, pos) in enumerate(zip(figure_sites.index, figure_positions)):
    axes[0, i].imshow(chips_11[row, :3].transpose(1, 2, 0))
    axes[1, i].imshow(chips_13[row, :3].transpose(1, 2, 0))
    axes[2, i].imshow(chips_2022[pos, :3].transpose(1, 2, 0))

for ax in axes.ravel():
    ax.set_xticks([])
    ax.set_yticks([])

axes[0, 0].set_ylabel("2011")
axes[1, 0].set_ylabel("2013")
axes[2, 0].set_ylabel("2022")
fig.suptitle(figure_title)
fig.tight_layout()
fig.savefig("charts/cnn_breezy_before_after.png", dpi=150)
plt.show()

# %%
#the same 10 figure sites in the NYS photos: 2012 (before), 2014 (after), 2022 (rebuilt)
fig_xy = sites.set_index("site_id").loc[figure_sites["site_id"], ["x", "y"]].reset_index()

for site_id, x, y in zip(fig_xy["site_id"], fig_xy["x"], fig_xy["y"]):
    fetch_nys_chip(2012, x, y, Path(f"data/nys/2012/{site_id}.png"))
    fetch_nys_chip(2014, x, y, Path(f"data/nys/2014/{site_id}.png"))
    fetch_nys_chip(2022, x, y, Path(f"data/nys/2022/{site_id}.png"))

print(len(fig_xy), "figure sites downloaded")

# %%
#2012 / 2014 / 2022 for each site, NYS 6 inch photos
fig, axes = plt.subplots(3, 10, figsize=(20, 6.6))

for i, site_id in enumerate(fig_xy["site_id"]):
    axes[0, i].imshow(read_nys_chip(Path(f"data/nys/2012/{site_id}.png")))
    axes[1, i].imshow(read_nys_chip(Path(f"data/nys/2014/{site_id}.png")))
    axes[2, i].imshow(read_nys_chip(Path(f"data/nys/2022/{site_id}.png")))

for ax in axes.ravel():
    ax.set_xticks([])
    ax.set_yticks([])

axes[0, 0].set_ylabel("spring 2012")
axes[1, 0].set_ylabel("spring 2014")
axes[2, 0].set_ylabel("2022")
fig.suptitle(figure_title + " (NYS orthophotos, 48 m across)")
fig.text(0.99, 0.01, "Imagery: NYS ITS Geospatial Services", ha="right", fontsize=8)
fig.tight_layout(rect=(0, 0.02, 1, 0.97))
fig.savefig("charts/nys_breezy_before_after.png", dpi=150)
plt.show()

# %% [markdown]
# ## Appendix A. Supervised models (not used in the memo)
# Four models get the 2011 to 2013 change features and predict lost / not lost:
# - **simple**: logistic regression on the 18 simple band features (a baseline)
# - **logreg**: logistic regression on all 1,042 features (ResNet18 change + simple)
# - **boosting**: gradient boosting on the simple features + the change score. In the pilot this beat boosting on all 1,042 features, and runs in seconds instead of 18 minutes.
# - **mlp**: a small PyTorch neural network on all features
# 
# Only labeled sites are used here. The unknown co-op buildings get their predictions at the end.
# 
# **Spatial cross-validation:** the 500 m squares are split into 5 groups. Each model trains on 4 and predicts the 5th, 5 times over.
# Every site gets a prediction from a model that never saw its square.
# 
# Lost homes are rare, so plain accuracy is useless (calling everything "not lost" would score 99%). Instead:
# - **PR-AUC**: average precision. Compare it to the share of positives, which is what random guessing gets.
# - **precision@50**: of the 50 sites the model is most sure about, how many are really lost?

# %%
#features for boosting: simple features + the change score
X_boost = np.column_stack([X_simple, sites["change_score"]])

#only labeled sites are used for training and scoring
labeled = sites["labeled"].to_numpy()

y = sites.loc[labeled, "label"].to_numpy()
groups = sites.loc[labeled, "group"].to_numpy()

#5 folds by 500 m square, keeping roughly the same share of positives in each fold
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

print(y.sum(), "positives out of", len(y), "sites, share =", round(y.mean(), 4))

# %%
#baseline: logistic regression on the simple band features
simple_model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))

p_simple = cross_val_predict(simple_model, X_simple[labeled], y, groups=groups, cv=cv, method="predict_proba")[:, 1]

# %%
#logistic regression on all features
#C is small so it doesn't memorize 1,000+ features, class_weight balances the rare positives
logreg_model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, class_weight="balanced", max_iter=3000))

p_logreg = cross_val_predict(logreg_model, X_all[labeled], y, groups=groups, cv=cv, method="predict_proba")[:, 1]

# %%
#gradient boosting on the simple features + change score
boost_model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, class_weight="balanced", random_state=SEED)

p_boost = cross_val_predict(boost_model, X_boost[labeled], y, groups=groups, cv=cv, method="predict_proba")[:, 1]

# %%
#small PyTorch network: features -> 64 -> 1
def train_mlp(X_train, y_train, X_test, epochs=150):
    torch.manual_seed(SEED)

    #scaling with the training part only
    scaler = StandardScaler().fit(X_train)
    X_train_t = torch.tensor(scaler.transform(X_train), dtype=torch.float32)
    X_test_t = torch.tensor(scaler.transform(X_test), dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)

    model = nn.Sequential(nn.Linear(X_train.shape[1], 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))

    #positives are rare, so mistakes on them count more
    pos_weight = torch.tensor([(y_train == 0).sum() / max((y_train == 1).sum(), 1)])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)

    #training: each epoch looks at all the training sites once
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn(model(X_train_t).squeeze(1), y_train_t)
        loss.backward()
        optimizer.step()

    #predicting the test part
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(X_test_t).squeeze(1)).numpy()

# %%
#same 5 spatial folds as the other models
X_all_labeled = X_all[labeled]
p_mlp = np.zeros(len(y))

for train_rows, test_rows in cv.split(X_all_labeled, y, groups):
    p_mlp[test_rows] = train_mlp(X_all_labeled[train_rows], y[train_rows], X_all_labeled[test_rows])

# %%
#scores for one model's predictions
def evaluate(y_true, p, k=50):
    top_k = y_true[np.argsort(-p)[:k]]
    return {
        "PR-AUC": round(average_precision_score(y_true, p), 3),
        "ROC-AUC": round(roc_auc_score(y_true, p), 3),
        f"precision@{k}": round(top_k.mean(), 3),
        f"recall@{k}": round(top_k.sum() / y_true.sum(), 3),
        "positives": int(y_true.sum()),
        "sites": len(y_true),
    }

# %%
#all models side by side, PR-AUC of random guessing = share of positives
results = pd.DataFrame({
    "simple": evaluate(y, p_simple),
    "logreg": evaluate(y, p_logreg),
    "boosting": evaluate(y, p_boost),
    "mlp": evaluate(y, p_mlp),
}).T

print("random guessing PR-AUC:", round(y.mean(), 3))
results

# %%
#confusion matrix for the best model, calling the top N sites "lost" where N = number of real positives
predictions = {"simple": p_simple, "logreg": p_logreg, "boosting": p_boost, "mlp": p_mlp}
best = results["PR-AUC"].idxmax()

n_positive = y.sum()
predicted_lost = np.zeros(len(y), dtype=int)
predicted_lost[np.argsort(-predictions[best])[:n_positive]] = 1

print("best model:", best)
print(pd.DataFrame(confusion_matrix(y, predicted_lost), index=["real: not lost", "real: lost"], columns=["predicted: not lost", "predicted: lost"]))

# %% [markdown]
# ### A2. Sensitivity: without the unusual lots
# Same models, trained and tested again without the high-leverage sites (co-op demolitions, condo lots, lots with 50+ units).
# If the scores drop a lot, the models were mostly learning what Breezy Point looks like rather than what a lost home looks like.

# %%
#labeled sites that are not on an unusual lot
regular = (~sites.loc[labeled, "high_leverage"]).to_numpy()

y_reg = y[regular]
groups_reg = groups[regular]

print(regular.sum(), "regular sites,", y_reg.sum(), "positives")

# %%
#re-running the three sklearn models on the regular sites only
p_simple_reg = cross_val_predict(simple_model, X_simple[labeled][regular], y_reg, groups=groups_reg, cv=cv, method="predict_proba")[:, 1]
p_logreg_reg = cross_val_predict(logreg_model, X_all[labeled][regular], y_reg, groups=groups_reg, cv=cv, method="predict_proba")[:, 1]
p_boost_reg = cross_val_predict(boost_model, X_boost[labeled][regular], y_reg, groups=groups_reg, cv=cv, method="predict_proba")[:, 1]

# %%
#comparing PR-AUC with and without the unusual lots
sensitivity = pd.DataFrame({
    "with all sites": [evaluate(y, p_simple)["PR-AUC"], evaluate(y, p_logreg)["PR-AUC"], evaluate(y, p_boost)["PR-AUC"], round(y.mean(), 3)],
    "without unusual lots": [evaluate(y_reg, p_simple_reg)["PR-AUC"], evaluate(y_reg, p_logreg_reg)["PR-AUC"], evaluate(y_reg, p_boost_reg)["PR-AUC"], round(y_reg.mean(), 3)],
}, index=["simple", "logreg", "boosting", "random guessing"])

sensitivity

# %% [markdown]
# ### A3. Saving the predictions
# One row per site with its label, flags, change score and each model's predicted chance of a lost home.
# Labeled sites get their cross-validation prediction (from a model that never saw their square). Unknown co-op buildings get a prediction from a model trained on all the labeled sites.
# Saved as CSV (for tables) and GeoPackage points (for QGIS).

# %%
#cross-validation predictions for the labeled sites
sites.loc[labeled, "p_simple"] = p_simple
sites.loc[labeled, "p_logreg"] = p_logreg
sites.loc[labeled, "p_boosting"] = p_boost
sites.loc[labeled, "p_mlp"] = p_mlp

# %%
#predictions for the unknown co-op buildings: each model trained on all the labeled sites
unknown = ~labeled

if unknown.any():
    sites.loc[unknown, "p_simple"] = simple_model.fit(X_simple[labeled], y).predict_proba(X_simple[unknown])[:, 1]
    sites.loc[unknown, "p_logreg"] = logreg_model.fit(X_all[labeled], y).predict_proba(X_all[unknown])[:, 1]
    sites.loc[unknown, "p_boosting"] = boost_model.fit(X_boost[labeled], y).predict_proba(X_boost[unknown])[:, 1]
    sites.loc[unknown, "p_mlp"] = train_mlp(X_all[labeled], y, X_all[unknown])

print(unknown.sum(), "unknown sites got predictions")

# %%
#lat/lon were already added in section 4 (lon, lat columns), so nothing to add here
print(sites[["site_id", "lon", "lat"]].head())

# %%
#saving
sites.drop(columns="geometry").to_csv(f"data/cnn/predictions_{RUN}.csv", index=False)
sites.to_file(f"data/cnn/predictions_{RUN}.gpkg", layer="sites", driver="GPKG")

print("saved", len(sites), "sites")

# %%
#the sites the best model is most sure about that aren't labeled lost (not lost + unknown): check these in the photos
unlabeled_top = sites[sites["label"] == 0].sort_values(f"p_{best}", ascending=False).head(10)

print(unlabeled_top[["BBL", "Address", "kind", "change_score", f"p_{best}"]])

show_pairs(unlabeled_top.index, f"Top unlabeled sites by {best} (top 2011, bottom 2013)", f"charts/cnn_top_unlabeled_{RUN}.png")

# %% [markdown]
# ## Notes and limits
# - **What goes in the memo:** the Breezy Point estimate and comparison table (section 11), the NYS before/after figure (`charts/nys_breezy_before_after.png`), and the cleared-lot medians (section 12). Everything else in this notebook is supporting work.
# - **What is left out, and why:**
#   - **The rebuild indicator (section 13).** It flags 99 / 81 / 76 / 80 sites in 2015 / 2017 / 2019 / 2022, while the Housing Database's new houses climb from 94 to 459. It doesn't follow real rebuilding, so differences between the photos are probably driving it.
#   - **The flagged counts.** They depend on the cut-off (138 at 0.44, 541 at 0.348). The estimate from hand labels replaces them.
#   - **The trained models (appendix).** Boosting does best (PR-AUC 0.108 vs 0.008 for random guessing, 0.066 vs 0.005 without the unusual lots), but it is trained on rough labels and its most confident unlabeled picks are mostly standing rowhouses on Beach 79 St.
# - **The estimate comes from hand labels.** 259 of the 260 sample sites were labeled from the NYS photos, including all 200 co-op sites (21 `gone`). Each decile's share `gone` × the Breezy Point sites in that decile, added up, gives about **298 buildings gone (95% range 189 to 406)** out of 2,770.
#   - The labels come from the spring 2014 photo, so this means "gone by spring 2014", not by the June 2013 NAIP photo. A few houses torn down in between push it up a little.
#   - The range only covers sampling (20 sites per decile). It doesn't cover labeling mistakes, and one person did all the labels.
#   - The share `gone` comes from all co-op lots and is applied to Breezy Point, which is 2,770 of the 2,975 co-op sites.
#   - A house destroyed with no demolition record and nothing in today's footprint layer isn't a site at all, so the estimate could be a little low.
# - **The change score alone misses many losses.** The best cut-off from the hand labels (0.44, best F1) has precision 0.73 and recall 0.38, so it finds the clearest losses but misses more than half. It rests on only 21 `gone` sites (recall drops to 0.24 at 0.45), so it's a rough number. That's why the count comes from the labeled sample, not from the flagged sites.
# - **The cut-off doesn't carry over to ordinary lots.** At 0.44 almost no regular lot is flagged, even the ones PLUTO shows cleared. For section 12 use the medians (0.275 for PLUTO-cleared lots vs 0.229 for all others), not the share flagged.
# - **A new build year is a strong sign of loss.** 19 of 27 sampled "coop rebuilt" sites (built 2012 or later) were `gone`, against 2 of 173 other co-op buildings.
# - **Labels used for training are rough.** A DOB filing means a demolition was filed, not that the house was gone in June 2013. The Housing Database completion date is better but only 13 jobs finished before the photo. PLUTO losses leave out record-only changes (the Redfern problem).
# - **The footprint layer is today's.** Houses demolished and never rebuilt are only there through demolition points. Houses rebuilt since 2012 are kept ("coop rebuilt").
# - **The photos differ.** 2011 was flown July-November and 2013 June-July, so leaves and shadows differ. The later photos have 0.5-0.6 m pixels (resampled to 1 m) and different months.
# - **ResNet18 was trained on everyday photos, not aerial ones**, and only sees red, green and blue. It's a fast starting point, not the best possible feature extractor.
# - **Chips are 48 m wide**, so on small Rockaway lots and dense bungalow rows a chip also shows the neighbors. A building next to a destroyed row can score high even if it survived. Hand labels only judged the building under the red cross.
# - **NYS orthophotos (section 9b)** are used for labeling and the figure only. The change score still comes from NAIP 2011 vs 2013.


