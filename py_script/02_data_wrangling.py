#02_data_wrangling

# %%
import geopandas as gpd

p11   = gpd.read_parquet("data/processed/p11.parquet")
p13   = gpd.read_parquet("data/processed/p13.parquet")
p26   = gpd.read_parquet("data/processed/p26.parquet")
siz   = gpd.read_parquet("data/processed/siz.parquet")
siz14 = gpd.read_parquet("data/processed/siz14.parquet")
cdta  = gpd.read_parquet("data/processed/cdta.parquet")
qn14  = gpd.read_parquet("data/processed/qn14.parquet")

# %%
#BBL (the tax lot ID) is stored as a decimal number like 4.155010e+09
#turning it into a whole number so matching lots between years is exact
p11["BBL"] = p11["BBL"].astype("int64")
p13["BBL"] = p13["BBL"].astype("int64")
p26["BBL"] = p26["BBL"].astype("int64")

print(p11["BBL"].head())

# %%
#checking that no lot shows up twice in a year, if it did the merges later would double count
print("2011 duplicates:", p11["BBL"].duplicated().sum())
print("2013 duplicates:", p13["BBL"].duplicated().sum())
print("2026 duplicates:", p26["BBL"].duplicated().sum())

# %%
#making a folder for the output tables
from pathlib import Path

Path("data/tables").mkdir(exist_ok = True)

# %% [markdown]
# ## Flagging parcels in the Sandy Inundation Zone

# %%
#importing pandas for making tables later
import pandas as pd

# %%
#siz14 is made of 11 separate pieces, combining them into one shape
zone = siz14.union_all()

# %%
#checking which 2011 lots overlap the zone, gives True or False for each lot
p11_overlap = p11.intersects(zone)

print(p11_overlap.head())

# %%
#turning True/False into yes/no and saving it as a new column called siz
p11["siz"] = p11_overlap.map({True: "yes", False: "no"})

print(p11["siz"].value_counts())

# %%
#doing the same for 2013
p13_overlap = p13.intersects(zone)
p13["siz"] = p13_overlap.map({True: "yes", False: "no"})

print(p13["siz"].value_counts())

# %%
#doing the same for 2026
p26_overlap = p26.intersects(zone)
p26["siz"] = p26_overlap.map({True: "yes", False: "no"})

print(p26["siz"].value_counts())

# %% [markdown]
# ### Checking the zone flag
# `intersects` counts a lot as "in the zone" even if only a sliver of it touches the zone.
# A stricter check is whether the middle of the lot is inside the zone. If the two give very different numbers, the results depend on the rule, so it is worth knowing.

# %%
#a point that is always inside the lot (like a center point, but never falls outside odd shaped lots)
#checking if that point is inside the zone
p11["siz_center"] = p11.representative_point().within(zone).map({True: "yes", False: "no"})
p13["siz_center"] = p13.representative_point().within(zone).map({True: "yes", False: "no"})
p26["siz_center"] = p26.representative_point().within(zone).map({True: "yes", False: "no"})

print(p11["siz_center"].value_counts())

# %%
#lots that touch the zone but whose center is outside it
p11_edge = p11[(p11["siz"] == "yes") & (p11["siz_center"] == "no")]
p13_edge = p13[(p13["siz"] == "yes") & (p13["siz_center"] == "no")]
p26_edge = p26[(p26["siz"] == "yes") & (p26["siz_center"] == "no")]

print("2011:", len(p11_edge), "edge lots,", p11_edge["UnitsRes"].sum(), "units")
print("2013:", len(p13_edge), "edge lots,", p13_edge["UnitsRes"].sum(), "units")
print("2026:", len(p26_edge), "edge lots,", p26_edge["UnitsRes"].sum(), "units")

# %% [markdown]
# ## Land use names

# %%
#PLUTO land use codes and what they mean (from the PLUTO data dictionary)
landuse_names = {
    "01": "One & Two Family",
    "02": "Multi-Family Walk-Up",
    "03": "Multi-Family Elevator",
    "04": "Mixed Res & Commercial",
    "05": "Commercial & Office",
    "06": "Industrial & Manufacturing",
    "07": "Transportation & Utility",
    "08": "Public Facilities & Institutions",
    "09": "Open Space & Recreation",
    "10": "Parking Facilities",
    "11": "Vacant Land",
}

# %%
#adding a column with the land use name, lots with no land use code become "Unknown"
p11["landuse_name"] = p11["LandUse"].map(landuse_names).fillna("Unknown")
p13["landuse_name"] = p13["LandUse"].map(landuse_names).fillna("Unknown")
p26["landuse_name"] = p26["LandUse"].map(landuse_names).fillna("Unknown")

print(p11[["LandUse", "landuse_name"]].head())

# %%
#grouping land uses into low density and higher density housing
housing_type = {
    "01": "Low density (1-2 family)",
    "02": "Higher density (multi-family walk-up)",
    "03": "Higher density (multi-family elevator)",
    "04": "Higher density (mixed residential/commercial)",
    "11": "Vacant land"
}

p11["housing_type"] = p11["LandUse"].map(housing_type).fillna("Non-residential")
p13["housing_type"] = p13["LandUse"].map(housing_type).fillna("Non-residential")
p26["housing_type"] = p26["LandUse"].map(housing_type).fillna("Non-residential")

# %% [markdown]
# ## Parcel counts

# %%
#keeping only the lots inside the zone
p11_siz = p11[p11["siz"] == "yes"]
p13_siz = p13[p13["siz"] == "yes"]
p26_siz = p26[p26["siz"] == "yes"]

# %%
#counting parcels, total and inside the zone
p11_parcels = len(p11)
p13_parcels = len(p13)
p26_parcels = len(p26)

p11_parcels_siz = len(p11_siz)
p13_parcels_siz = len(p13_siz)
p26_parcels_siz = len(p26_siz)

print("2011:", p11_parcels, "total,", p11_parcels_siz, "in siz")
print("2013:", p13_parcels, "total,", p13_parcels_siz, "in siz")
print("2026:", p26_parcels, "total,", p26_parcels_siz, "in siz")

# %% [markdown]
# ## Residential units

# %%
#adding up residential units, total and inside the zone
p11_units = p11["UnitsRes"].sum()
p13_units = p13["UnitsRes"].sum()
p26_units = p26["UnitsRes"].sum()

p11_units_siz = p11_siz["UnitsRes"].sum()
p13_units_siz = p13_siz["UnitsRes"].sum()
p26_units_siz = p26_siz["UnitsRes"].sum()

print("2011:", p11_units, "total,", p11_units_siz, "in siz")
print("2013:", p13_units, "total,", p13_units_siz, "in siz")
print("2026:", p26_units, "total,", p26_units_siz, "in siz")

# %%
#adding up units in the zone for each housing type
p11_type_units = p11_siz.groupby("housing_type")["UnitsRes"].sum()
p13_type_units = p13_siz.groupby("housing_type")["UnitsRes"].sum()
p26_type_units = p26_siz.groupby("housing_type")["UnitsRes"].sum()

# %%
#putting the three years together in a table and calculating changes
housing_siz = pd.DataFrame({
    "2011": p11_type_units,
    "2013": p13_type_units,
    "2026": p26_type_units,
})

housing_siz["change 2011-13"] = housing_siz["2013"] - housing_siz["2011"]
housing_siz["change 2013-26"] = housing_siz["2026"] - housing_siz["2013"]
housing_siz["change 2011-26"] = housing_siz["2026"] - housing_siz["2011"]

housing_siz

# %%
#matching each zone lot's 2011 housing type to its 2026 housing type
type_11_26 = p11_siz[["BBL", "housing_type"]].merge(
    p26[["BBL", "housing_type"]],
    on = "BBL",
    suffixes = ("_2011", "_2026")
)
#rows are 2011, columns are 2026
pd.crosstab(type_11_26["housing_type_2011"], type_11_26["housing_type_2026"])

# %%
#matching each zone lot's 2011 housing type to its 2013 housing type
type_11_13 = p11_siz[["BBL", "housing_type"]].merge(
    p13[["BBL", "housing_type"]],
    on = "BBL",
    suffixes = ("_2011", "_2013")
)
#rows are 2011, columns are 2013
pd.crosstab(type_11_13["housing_type_2011"], type_11_13["housing_type_2013"])

# %%
#matching each zone lot's 2013 housing type to its 2026 housing type
#starting from p13_siz (not all of p13) so it matches the other two tables
type_13_26 = p13_siz[["BBL", "housing_type"]].merge(
    p26[["BBL", "housing_type"]],
    on = "BBL",
    suffixes = ("_2013", "_2026")
)
#rows are 2013, columns are 2026
pd.crosstab(type_13_26["housing_type_2013"], type_13_26["housing_type_2026"])

# %%
#what percent of residential units are in the zone each year
print("2011:", round(100 * p11_units_siz / p11_units, 1), "%")
print("2013:", round(100 * p13_units_siz / p13_units, 1), "%")
print("2026:", round(100 * p26_units_siz / p26_units, 1), "%")

# %% [markdown]
# ## Land use shifts in the zone

# %%
#counting how many lots in the zone are in each land use
p11_landuse = p11_siz["landuse_name"].value_counts()
p13_landuse = p13_siz["landuse_name"].value_counts()
p26_landuse = p26_siz["landuse_name"].value_counts()

print(p11_landuse)

# %%
#putting the three years side by side in one table
landuse_siz = pd.DataFrame({
    "2011": p11_landuse,
    "2013": p13_landuse,
    "2026": p26_landuse,
})

#adding a column for the change from 2011 to 2026
landuse_siz["change 2011-13"] = landuse_siz["2013"] - landuse_siz["2011"]
landuse_siz["change 2013-26"] = landuse_siz["2026"] - landuse_siz["2013"]
landuse_siz["change 2011-26"] = landuse_siz["2026"] - landuse_siz["2011"]


landuse_siz

# %%
landuse_siz.to_csv("data/tables/landuse_siz.csv")

# %% [markdown]
# ## Flood loss (inside siz)
# Lots in the zone that had homes in 2011 but have fewer residential units in a later year.
# Lots are matched across years by BBL (the tax lot ID). Lots that were merged or renumbered won't match, so these are minimum counts.

# %%
#2011 lots in the zone that had at least 1 residential unit
p11_homes = p11_siz[p11_siz["UnitsRes"] > 0]

print(len(p11_homes))

# %%
#matching those lots to 2013 by BBL, so we can see their units in both years
homes_11_13 = p11_homes[["BBL", "UnitsRes"]].merge(
    p13[["BBL", "UnitsRes"]],
    on = "BBL",
    suffixes = ("_2011", "_2013")
)

print(homes_11_13.head())

# %%
#fixing so its 2011 units - 2013 units
lost_13 = homes_11_13[homes_11_13["UnitsRes_2013"] < homes_11_13["UnitsRes_2011"]].copy()

#subtracting 2013 from 2011 to get unit lost
lost_13["units_lost"] = lost_13["UnitsRes_2011"] - lost_13["UnitsRes_2013"]

#total lost
lost_units_13 = lost_13["units_lost"].sum()
lost_lots_13 = len(lost_13)

print("From 2011 to 2013:", lost_lots_13, "lots lost their homes,", lost_units_13, "units lost")

# %%
#doing the same for 2026
homes_11_26 = p11_homes[["BBL", "UnitsRes"]].merge(
    p26[["BBL", "UnitsRes"]],
    on = "BBL",
    suffixes = ("_2011", "_2026")
)

lost_26 = homes_11_26[homes_11_26["UnitsRes_2026"] < homes_11_26["UnitsRes_2011"]].copy()

lost_26["units_lost"] = lost_26["UnitsRes_2011"] - lost_26["UnitsRes_2026"]

lost_lots_26 = len(lost_26)
lost_units_26 = lost_26["units_lost"].sum()

print("From 2011 to 2026:", lost_lots_26, "lots lost their homes,", lost_units_26, "units lost")

# %%
#total units just for reference
total_units_11 = p11_siz["UnitsRes"].sum()
total_units_13 = p13_siz["UnitsRes"].sum()
total_units_26 = p26_siz["UnitsRes"].sum()

total_units = pd.DataFrame({
    "year": [2011, 2013, 2026],
    "total_units": [total_units_11, total_units_13, total_units_26]
})

total_units["change"] = total_units["total_units"].diff()
total_units["pct_change"] = (total_units["total_units"].pct_change() * 100).round(2)

print(total_units.to_string(index=False))

# %%
#trying to seperate out redevelopment from lost units
#2011 units for every lot in the siz
units_all = p11_siz[["BBL", "UnitsRes"]].rename(columns={"UnitsRes": "u11"})

#adding 2013 and 2026 units by BBL
units_all = units_all.merge(p13[["BBL", "UnitsRes"]].rename(columns={"UnitsRes": "u13"}), on="BBL", how="left")
units_all = units_all.merge(p26[["BBL", "UnitsRes"]].rename(columns={"UnitsRes": "u26"}), on="BBL", how="left")

#only keeping lots that lost units
lost = units_all[units_all["u13"] < units_all["u11"]].copy()
lost["loss"] = lost["u11"] - lost["u13"]

#loss vs recovery vs redevelopment
lost["u26"] = lost["u26"].fillna(0)
lost["recovered"] = (lost["u26"] - lost["u13"]).clip(lower=0)
lost["recovered"] = lost["recovered"].clip(upper=lost["loss"])
lost["still_lost"] = lost["loss"] - lost["recovered"]

#sort by still lost units, descending
print("top still lost:", lost.sort_values("still_lost", ascending=False).head(), sep="\n")
#sort by recovered units, descending
print("\ntop recovered:", lost.sort_values("recovered", ascending=False).head(), sep="\n")
#sort by loss, descending
print("\ntop loss:", lost.sort_values("loss", ascending=False).head(), sep="\n")

# %% [markdown]
# Top loss is 14-56 BEACH CHANNEL DRIVE, which is part of Redfern Houses NYCHA public housing development. It has 9 buildings

# %% [markdown]
# ## Checking the losses: did the buildings actually change?
# PLUTO is a tax assessment record, not a building count, so unit numbers can change just because a record was corrected.
# Redfern Houses is the clearest case: in all three years it has the same 9 buildings, the same lot shape and about the same floor area (644,035 sqft in 2011 and 2013, 661,319 in 2026), but its units go 3,724 → 1,812 → 604. NYCHA lists Redfern as 604 apartments, and 1,812 is exactly 3 × 604.
# 
# Instead of removing that one lot by hand, the same rule is applied to **every** lot:
# a change is **record-only** when the units went up or down but the lot still has the same number of buildings with about the same floor area (within 5%).
# Everything stays in the data. The record-only changes are reported next to the as-recorded numbers so both can be seen.

# %%
#matching every 2011 zone lot to 2013, keeping units, floor area and number of buildings
check_11_13 = p11_siz[["BBL", "Address", "UnitsRes", "BldgArea", "NumBldgs"]].merge(
    p13[["BBL", "UnitsRes", "BldgArea", "NumBldgs"]],
    on = "BBL",
    suffixes = ("_2011", "_2013")
)

print(len(check_11_13), "of", len(p11_siz), "zone lots found in 2013")

# %%
#change in units on each lot
check_11_13["unit_change"] = check_11_13["UnitsRes_2013"] - check_11_13["UnitsRes_2011"]

#how much the floor area changed, as a share of the 2011 floor area (0.05 = 5%)
check_11_13["area_change"] = (check_11_13["BldgArea_2013"] - check_11_13["BldgArea_2011"]).abs() / check_11_13["BldgArea_2011"]

# %%
#record-only: units changed, but same number of buildings and floor area within 5%
#lots with no floor area in 2011 get NaN for area_change, NaN <= 0.05 is False, so they never count as record-only
check_11_13["record_only"] = (
    (check_11_13["unit_change"] != 0)
    & (check_11_13["NumBldgs_2013"] == check_11_13["NumBldgs_2011"])
    & (check_11_13["area_change"] <= 0.05)
)

print("lots whose units changed:", (check_11_13["unit_change"] != 0).sum())
print("of those, record-only:", check_11_13["record_only"].sum())

# %%
#the record-only lots with the biggest changes
print(check_11_13[check_11_13["record_only"]].sort_values("unit_change").head(10).to_string())

# %%
#units changed on record-only lots
record_only_11_13 = check_11_13[check_11_13["record_only"]]["unit_change"].sum()

#the net change in zone units from the earlier cell
net_11_13 = p13_units_siz - p11_units_siz

#everything that is not record-only (buildings changed, lots split/merged, new lots)
building_11_13 = net_11_13 - record_only_11_13

print("net change 2011-13:", net_11_13)
print("record-only part:", record_only_11_13)
print("building change part:", building_11_13)

# %%
#does the 5% cutoff matter? trying 0% (exactly the same floor area) and 10%
same_bldgs_11_13 = (check_11_13["unit_change"] != 0) & (check_11_13["NumBldgs_2013"] == check_11_13["NumBldgs_2011"])

print("0%: ", check_11_13[same_bldgs_11_13 & (check_11_13["area_change"] <= 0)]["unit_change"].sum())
print("5%: ", check_11_13[same_bldgs_11_13 & (check_11_13["area_change"] <= 0.05)]["unit_change"].sum())
print("10%:", check_11_13[same_bldgs_11_13 & (check_11_13["area_change"] <= 0.10)]["unit_change"].sum())

# %% [markdown]
# Same check for 2013 to 2026.

# %%
#matching every 2013 zone lot to 2026
check_13_26 = p13_siz[["BBL", "Address", "UnitsRes", "BldgArea", "NumBldgs"]].merge(
    p26[["BBL", "UnitsRes", "BldgArea", "NumBldgs"]],
    on = "BBL",
    suffixes = ("_2013", "_2026")
)

check_13_26["unit_change"] = check_13_26["UnitsRes_2026"] - check_13_26["UnitsRes_2013"]
check_13_26["area_change"] = (check_13_26["BldgArea_2026"] - check_13_26["BldgArea_2013"]).abs() / check_13_26["BldgArea_2013"]

check_13_26["record_only"] = (
    (check_13_26["unit_change"] != 0)
    & (check_13_26["NumBldgs_2026"] == check_13_26["NumBldgs_2013"])
    & (check_13_26["area_change"] <= 0.05)
)

print(len(check_13_26), "of", len(p13_siz), "zone lots found in 2026")
print("lots whose units changed:", (check_13_26["unit_change"] != 0).sum())
print("of those, record-only:", check_13_26["record_only"].sum())

# %%
#the record-only lots with the biggest changes
print(check_13_26[check_13_26["record_only"]].sort_values("unit_change").head(10).to_string())

# %%
#splitting the 2013-26 change the same way
record_only_13_26 = check_13_26[check_13_26["record_only"]]["unit_change"].sum()
net_13_26 = p26_units_siz - p13_units_siz
building_13_26 = net_13_26 - record_only_13_26

print("net change 2013-26:", net_13_26)
print("record-only part:", record_only_13_26)
print("building change part:", building_13_26)

# %%
#checking the cutoff for 2013-26 too
same_bldgs_13_26 = (check_13_26["unit_change"] != 0) & (check_13_26["NumBldgs_2026"] == check_13_26["NumBldgs_2013"])

print("0%: ", check_13_26[same_bldgs_13_26 & (check_13_26["area_change"] <= 0)]["unit_change"].sum())
print("5%: ", check_13_26[same_bldgs_13_26 & (check_13_26["area_change"] <= 0.05)]["unit_change"].sum())
print("10%:", check_13_26[same_bldgs_13_26 & (check_13_26["area_change"] <= 0.10)]["unit_change"].sum())

# %%
#Redfern at 0% vs 5%: its floor area went from 644,035 to 661,319 (+2.7%) between 2013 and 2026
#so with a 0% cutoff it is not record-only in 2013-26, with 5% it is
print(check_13_26[check_13_26["BBL"] == 4155010002][["Address", "UnitsRes_2013", "UnitsRes_2026", "area_change", "record_only"]])

# %%
#table: change in zone units as recorded, split into the record-only part and the building change part
#as recorded = record-only + building change, for each period
q1_table = pd.DataFrame({
    "As recorded in PLUTO": [net_11_13, net_13_26, net_11_13 + net_13_26],
    "Record-only changes": [record_only_11_13, record_only_13_26, record_only_11_13 + record_only_13_26],
    "Building change (record-only set aside)": [building_11_13, building_13_26, building_11_13 + building_13_26],
}, index = [
    "Change 2011-13",
    "Change 2013-26",
    "Change 2011-26",
])

q1_table.to_csv("data/tables/q1_loss_vs_rebuild.csv")

q1_table

# %%
#check: as recorded = record-only + building change
print(net_11_13 == record_only_11_13 + building_11_13)
print(net_13_26 == record_only_13_26 + building_13_26)

# %%
#adding the record-only flag to the lost lots table from above
lost = lost.merge(check_11_13[["BBL", "record_only"]], on = "BBL", how = "left")

print(lost[["BBL", "u11", "u13", "u26", "loss", "record_only"]].sort_values("loss", ascending = False).head(10))

# %%
#lost lots whose BBL no longer exists in 2026, their u26 was filled with 0 above
#so any rebuilding on a renumbered lot would be missed
lost_missing_26 = lost[~lost["BBL"].isin(p26["BBL"])]

print(len(lost_missing_26), "of", len(lost), "lost lots have no matching BBL in 2026")
print(lost_missing_26)

# %%
#for those, looking up which 2026 lot now sits where the 2011 lot was, using the 2011 lot's inside point
missing_points = p11[p11["BBL"].isin(lost_missing_26["BBL"])][["BBL", "geometry"]].copy()
missing_points["geometry"] = missing_points.representative_point()

missing_26 = gpd.sjoin(
    missing_points,
    p26[["BBL", "UnitsRes", "geometry"]].rename(columns = {"BBL": "BBL_2026", "UnitsRes": "UnitsRes_2026"}),
    how = "left",
    predicate = "within",
)

print(missing_26[["BBL", "BBL_2026", "UnitsRes_2026"]])

# %%
#split 2013 and 2026 growth
#how many lost units came back, and how many are still gone
units_recovered = lost["recovered"].sum()
units_still_lost = lost["still_lost"].sum()

print("units lost 2011-13:", lost["loss"].sum())
print("recovered by 2026:", units_recovered)
print("still lost in 2026:", units_still_lost)

#the growth from 2013 to 2026, using the totals you already made
growth_13_26 = total_units_26 - total_units_13

#the growth that wasn't rebuilding lost housing happened somewhere else
growth_elsewhere = growth_13_26 - units_recovered

print("growth 2013-26:", growth_13_26)
print("rebuilt lost housing:", units_recovered)
print("development elsewhere:", growth_elsewhere)

#what percent of the growth was rebuilding vs new development
print("rebuilt:", round(100 * units_recovered / growth_13_26, 1), "%")
print("elsewhere:", round(100 * growth_elsewhere / growth_13_26, 1), "%")

# %%
#every lost lot starts as "still lost"
lost["status"] = "still lost"

#some units came back
lost.loc[lost["recovered"] > 0, "status"] = "partly back"

#back to its 2011 units or more
lost.loc[lost["u26"] >= lost["u11"], "status"] = "fully back"

#how many units are in each group
print("all lost lots", lost.groupby("status")[["loss", "recovered"]].sum(), sep="\n")

#same thing, split by whether the loss was record-only
print("\nby record-only", lost.groupby(["record_only", "status"])[["loss", "recovered"]].sum(), sep="\n")

# %%
#as recorded: every lost lot
lost_rec = lost["loss"].sum()
recovered_rec = lost["recovered"].sum()
still_lost_rec = lost["still_lost"].sum()
elsewhere_rec = growth_13_26 - recovered_rec

#record-only lots set aside: only lots where the buildings changed
#(the same rule as above, used on every lot, nothing is removed by hand)
lost_bld = lost[lost["record_only"] == False]

lost_b = lost_bld["loss"].sum()
recovered_b = lost_bld["recovered"].sum()
still_lost_b = lost_bld["still_lost"].sum()
#growth 2013-26 without the record-only changes
elsewhere_b = building_13_26 - recovered_b

#putting them in a table, each column is a list of numbers and index gives the row names
recovery_table = pd.DataFrame({
    "As recorded in PLUTO": [lost_rec, recovered_rec, still_lost_rec, growth_13_26, elsewhere_rec],
    "Record-only changes set aside": [lost_b, recovered_b, still_lost_b, building_13_26, elsewhere_b],
}, index = [
    "Units lost 2011-13 (lots that lost units)",
    "Recovered on the same lot by 2026",
    "Still lost in 2026",
    "Net zone growth 2013-26",
    "Development elsewhere (growth minus recovered)",
])

recovery_table.to_csv("data/tables/recovery_table.csv")

recovery_table

# %% [markdown]
# ## Where the 2013-26 growth came from
# Splitting the net change into pieces: units added or removed on lots that exist in both years, units on new lots (new or renumbered BBLs), and units on lots that no longer exist.

# %%
#lots that exist in both years: units added and units removed, building changes only
gains_13_26 = check_13_26[(check_13_26["unit_change"] > 0) & (check_13_26["record_only"] == False)]["unit_change"].sum()
losses_13_26 = check_13_26[(check_13_26["unit_change"] < 0) & (check_13_26["record_only"] == False)]["unit_change"].sum()

print("units added on existing lots:", gains_13_26)
print("units removed on existing lots:", losses_13_26)
print("record-only change:", record_only_13_26)

# %%
#2026 zone lots whose BBL didn't exist in 2013 (new or renumbered lots)
new_lots_26 = p26_siz[~p26_siz["BBL"].isin(p13["BBL"])]

#2013 zone lots whose BBL is gone by 2026
gone_lots_13 = p13_siz[~p13_siz["BBL"].isin(p26["BBL"])]

print("new lots:", len(new_lots_26), "with", new_lots_26["UnitsRes"].sum(), "units")
print("gone lots:", len(gone_lots_13), "with", gone_lots_13["UnitsRes"].sum(), "units")

# %%
#the pieces should add up to the net change
#anything left over comes from lots that moved in or out of the zone between years (zone flag uses each year's lot shape)
pieces = gains_13_26 + losses_13_26 + record_only_13_26 + new_lots_26["UnitsRes"].sum() - gone_lots_13["UnitsRes"].sum()
zone_edge = net_13_26 - pieces

print("sum of pieces:", pieces)
print("net change:", net_13_26)
print("left over (zone edge):", zone_edge)

# %%
#putting the pieces in a table
gross_13_26 = pd.DataFrame({
    "units": [
        gains_13_26,
        losses_13_26,
        record_only_13_26,
        new_lots_26["UnitsRes"].sum(),
        -gone_lots_13["UnitsRes"].sum(),
        zone_edge,
        net_13_26,
    ]
}, index = [
    "Added on existing lots (buildings changed)",
    "Removed on existing lots (buildings changed)",
    "Record-only changes",
    "On new or renumbered lots",
    "On lots that no longer exist",
    "Lots moving in/out of zone edge",
    "Net change 2013-26",
])

gross_13_26.to_csv("data/tables/q1_gross_change_13_26.csv")

gross_13_26

# %%
#the biggest gains 2013-26 in the zone, new lots get 0 units for 2013
top_gains = p26_siz[["BBL", "Address", "UnitsRes", "YearBuilt", "landuse_name"]].merge(
    p13[["BBL", "UnitsRes"]],
    on = "BBL",
    how = "left",
    suffixes = ("_2026", "_2013")
)
top_gains["UnitsRes_2013"] = top_gains["UnitsRes_2013"].fillna(0)
top_gains["gain"] = top_gains["UnitsRes_2026"] - top_gains["UnitsRes_2013"]

top_gains = top_gains.sort_values("gain", ascending = False).head(10)
top_gains.to_csv("data/tables/q1_top_gains_13_26.csv", index = False)

top_gains

# %% [markdown]
# ## Checking against DOB demolition permits
# PLUTO only shows what the tax records say. The DOB Job Application Filings (job type DM, demolition) are a separate record of buildings that were actually torn down.
# Filings are kept from the day of the storm (Oct 29, 2012) to the end of 2014, only for buildings that had homes, and only jobs that got a permit or were signed off:
# R = permit issued, Q = partial permit, X = signed off.

# %%
#loading the DOB demolition filings for CD14
dob = pd.read_csv("data/labels/dob_demolitions_cd14.csv", dtype = {"block": str, "lot": str})

print(len(dob), "filings")
print(dob["job_status"].value_counts())

# %%
#turning the filing date into a real date
dob["date"] = pd.to_datetime(dob["pre__filing_date"], format = "%m/%d/%Y")

#building the BBL: borough 4 (Queens) + 5 digit block + 4 digit lot
dob["BBL"] = 4000000000 + dob["block"].astype(int) * 10000 + dob["lot"].astype(int)

print(dob[["block", "lot", "BBL", "date"]].head())

# %%
#filings per year, the storm shows up as the spike in 2013
print(dob.groupby(dob["date"].dt.year).size())

# %%
#keeping filings from the storm to the end of 2014
dob_post = dob[(dob["date"] >= "2012-10-29") & (dob["date"] <= "2014-12-31")]

#only buildings that had homes (drops garages and sheds)
dob_post = dob_post[dob_post["existing_dwelling_units"] > 0]

#only jobs that got a permit or were signed off
dob_post = dob_post[dob_post["job_status"].isin(["R", "Q", "X"])]

#one row per job: a job can have more than one document (01, 02, ...), and each one repeats the same homes
print(len(dob_post), "rows before,", dob_post["job__"].nunique(), "jobs")
dob_post = dob_post.drop_duplicates("job__")

print(len(dob_post), "filings,", dob_post["BBL"].nunique(), "lots,", dob_post["existing_dwelling_units"].sum(), "homes")

# %%
#adding the 2011 zone flag to each filing
dob_post = dob_post.merge(p11[["BBL", "siz"]], on = "BBL", how = "left")

print(dob_post.groupby("siz", dropna = False)["existing_dwelling_units"].sum())

# %%
#which lots had the most demolished homes
dob_by_lot = dob_post.groupby("BBL")["existing_dwelling_units"].sum().sort_values(ascending = False)

print(dob_by_lot.head(10))

# %% [markdown]
# The top 3 lots are the **Breezy Point Cooperative**. The whole community (about 2,800 homes) sits on 3 tax lots, so PLUTO only has one row per lot. Homes that burned or washed away in Sandy barely change those rows, but DOB has one demolition filing per house.

# %%
#the 3 Breezy Point co-op lots in each PLUTO year
breezy = [4163500400, 4163400050, 4163500300]

print(p11[p11["BBL"].isin(breezy)][["BBL", "Address", "UnitsRes", "NumBldgs"]])
print(p13[p13["BBL"].isin(breezy)][["BBL", "Address", "UnitsRes", "NumBldgs"]])
print(p26[p26["BBL"].isin(breezy)][["BBL", "Address", "UnitsRes", "NumBldgs"]])

# %%
#homes demolished on co-op lots vs everywhere else
dob_post["breezy"] = dob_post["BBL"].isin(breezy)

dob_homes = dob_post["existing_dwelling_units"].sum()
dob_homes_breezy = dob_post[dob_post["breezy"]]["existing_dwelling_units"].sum()
dob_homes_other = dob_post[~dob_post["breezy"]]["existing_dwelling_units"].sum()

#only inside the zone, so it can be compared with the PLUTO zone numbers
dob_homes_siz = dob_post[dob_post["siz"] == "yes"]["existing_dwelling_units"].sum()

print("all:", dob_homes, " breezy point co-op:", dob_homes_breezy, " other lots:", dob_homes_other, " in zone:", dob_homes_siz)

# %%
#putting PLUTO and DOB side by side for 2011-13
dob_vs_pluto = pd.DataFrame({
    "units": [
        net_11_13,
        record_only_11_13,
        building_11_13,
        -lost_bld["loss"].sum(),
        -dob_homes_siz,
        -dob_homes,
        -dob_homes_breezy,
        -dob_homes_other,
    ]
}, index = [
    "PLUTO: net change in zone units 2011-13",
    "PLUTO: record-only part",
    "PLUTO: building change part",
    "PLUTO: units lost on lots where buildings changed",
    "DOB: homes demolished in zone, permits Oct 2012 - Dec 2014",
    "DOB: homes demolished, all CD14",
    "DOB: of which Breezy Point co-op lots",
    "DOB: of which all other lots",
])

dob_vs_pluto.to_csv("data/tables/q1_dob_vs_pluto.csv")

dob_vs_pluto

# %% [markdown]
# PLUTO 13v1 was compiled only a few months after the storm, before most demolition permits were filed, and it can't see houses inside the co-op lots.
# So the 2011-13 PLUTO change is **not** a good count of homes destroyed. DOB demolitions are a better minimum count of homes physically lost.

# %% [markdown]
# Outside SIZ

# %%
#lots outside the zone each year
p11_out = p11[p11["siz"] == "no"]
p13_out = p13[p13["siz"] == "no"]
p26_out = p26[p26["siz"] == "no"]

#units outside the zone
p11_units_out = p11_out["UnitsRes"].sum()
p13_units_out = p13_out["UnitsRes"].sum()
p26_units_out = p26_out["UnitsRes"].sum()

print("2011:", p11_units_out)
print("2013:", p13_units_out)
print("2026:", p26_units_out)

# %%
#check: inside + outside should equal the total
print(p11_units_siz + p11_units_out == p11_units)
print(p13_units_siz + p13_units_out == p13_units)
print(p26_units_siz + p26_units_out == p26_units)

# %%
#comparing growth inside and outside the zone
in_out = pd.DataFrame({
    "in zone": [p11_units_siz, p13_units_siz, p26_units_siz],
    "outside zone": [p11_units_out, p13_units_out, p26_units_out],
}, index = ["2011", "2013", "2026"])

in_out["in zone % of CD14"] = (100 * in_out["in zone"] / (in_out["in zone"] + in_out["outside zone"])).round(1)

print(in_out)
print("\nchange 2013-26 in zone:", p26_units_siz - p13_units_siz)
print("change 2013-26 outside:", p26_units_out - p13_units_out)

# %% [markdown]
# ## Q2: Lots cleared after the storm, what are they today?
# A lot counts as **cleared after the storm** if either:
# 1. **PLUTO:** it had a building in 2011 (floor area > 0 and not vacant or parking) and in 2013 it had no floor area or was vacant or parking, or
# 2. **DOB:** it got a home demolition permit between Oct 29, 2012 and Dec 31, 2014 (`dob_post` from above).
# 
# The Breezy Point co-op lots are kept but reported on their own line, since one lot holds hundreds of houses and its land use can't show whether single houses were rebuilt.

# %%
#2011 lot info, renamed so the year is in every column name
c11 = p11[["BBL", "Address", "siz", "LandUse", "UnitsRes", "BldgArea", "NumBldgs", "geometry"]].rename(columns = {
    "LandUse": "LandUse_2011",
    "UnitsRes": "UnitsRes_2011",
    "BldgArea": "BldgArea_2011",
    "NumBldgs": "NumBldgs_2011",
})

#2013 lot info
c13 = p13[["BBL", "LandUse", "BldgArea"]].rename(columns = {
    "LandUse": "LandUse_2013",
    "BldgArea": "BldgArea_2013",
})

#keeping every 2011 lot (how="left"), lots missing in 2013 get NaN
clear_check = c11.merge(c13, on = "BBL", how = "left")

print(len(clear_check))

# %%
#had a building in 2011
had_building = (clear_check["BldgArea_2011"] > 0) & (~clear_check["LandUse_2011"].isin(["10", "11"]))

#building gone in 2013
gone_2013 = (clear_check["BldgArea_2013"] == 0) | (clear_check["LandUse_2013"].isin(["10", "11"]))

clear_check["pluto_cleared"] = had_building & gone_2013

#DOB home demolition after the storm
clear_check["dob_demo"] = clear_check["BBL"].isin(dob_post["BBL"])

print("PLUTO cleared:", clear_check["pluto_cleared"].sum())
print("DOB demolition:", clear_check["dob_demo"].sum())
print("both:", (clear_check["pluto_cleared"] & clear_check["dob_demo"]).sum())

# %%
#keeping lots that were cleared by either definition
cleared_lots = clear_check[clear_check["pluto_cleared"] | clear_check["dob_demo"]].copy()

#marking the co-op lots
cleared_lots["breezy"] = cleared_lots["BBL"].isin(breezy)

print(len(cleared_lots), "cleared lots,", cleared_lots["breezy"].sum(), "of them Breezy Point co-op")
print(cleared_lots["siz"].value_counts())

# %%
#looking up what is on each cleared lot in 2026
#using the 2011 lot's inside point, so lots that were renumbered or merged are still found
cleared_points = cleared_lots.copy()
cleared_points["geometry"] = cleared_points.representative_point()

lots_26 = p26[["BBL", "LandUse", "UnitsRes", "OwnerType", "geometry"]].rename(columns = {
    "BBL": "BBL_2026",
    "LandUse": "LandUse_2026",
    "UnitsRes": "UnitsRes_2026",
    "OwnerType": "OwnerType_2026",
})

cleared_26 = gpd.sjoin(cleared_points, lots_26, how = "left", predicate = "within")

#a point should fall in only one 2026 lot, checking for doubles
print(len(cleared_points), len(cleared_26))
print("same BBL in 2026:", (cleared_26["BBL"] == cleared_26["BBL_2026"]).sum())

# %%
#what each 2026 land use means for a cleared lot
status_names = {
    "11": "Still vacant",
    "10": "Parking",
    "01": "Rebuilt as housing",
    "02": "Rebuilt as housing",
    "03": "Rebuilt as housing",
    "04": "Rebuilt as housing",
}

cleared_26["status_2026"] = cleared_26["LandUse_2026"].map(status_names).fillna("Other use")

#lots with no 2026 land use at all
cleared_26.loc[cleared_26["LandUse_2026"].isna(), "status_2026"] = "No land use in 2026"

print(cleared_26["status_2026"].value_counts())

# %%
#the co-op lots on their own, their land use stays 01 so it doesn't tell us much
print(cleared_26[cleared_26["breezy"]][["BBL", "Address", "UnitsRes_2011", "UnitsRes_2026", "status_2026"]])

# %%
#every cleared lot except the co-op lots
cleared_single = cleared_26[~cleared_26["breezy"]]

#all of CD14
q2_all = cleared_single["status_2026"].value_counts()

#only inside the zone
q2_siz = cleared_single[cleared_single["siz"] == "yes"]["status_2026"].value_counts()

#by each definition
q2_pluto = cleared_single[cleared_single["pluto_cleared"]]["status_2026"].value_counts()
q2_dob = cleared_single[cleared_single["dob_demo"]]["status_2026"].value_counts()

# %%
#table of counts and percents
q2_table = pd.DataFrame({
    "all CD14": q2_all,
    "in zone": q2_siz,
    "PLUTO cleared": q2_pluto,
    "DOB demolition": q2_dob,
}).fillna(0).astype(int)

q2_table["all CD14 %"] = (100 * q2_table["all CD14"] / q2_table["all CD14"].sum()).round(1)
q2_table["in zone %"] = (100 * q2_table["in zone"] / q2_table["in zone"].sum()).round(1)
q2_table["PLUTO cleared %"] = (100 * q2_table["PLUTO cleared"] / q2_table["PLUTO cleared"].sum()).round(1)
q2_table["DOB demolition %"] = (100 * q2_table["DOB demolition"] / q2_table["DOB demolition"].sum()).round(1)

q2_table.to_csv("data/tables/q2_cleared_lots_2026_status.csv")

q2_table

# %%
#checks: percents add to 100, and lots add up to the number of non co-op cleared lots
print(q2_table["all CD14 %"].sum(), q2_table["in zone %"].sum())
print(q2_table["all CD14"].sum() == len(cleared_single))

# %%
#the headline number: share of cleared lots that are still vacant or parking in 2026
still_empty = cleared_single["status_2026"].isin(["Still vacant", "Parking"])
still_empty_siz = still_empty & (cleared_single["siz"] == "yes")

print("all CD14:", still_empty.sum(), "of", len(cleared_single), "=", round(100 * still_empty.mean(), 1), "%")
print("in zone:", still_empty_siz.sum(), "of", (cleared_single["siz"] == "yes").sum(), "=",
      round(100 * still_empty_siz.sum() / (cleared_single["siz"] == "yes").sum(), 1), "%")

# %%
#who owns the cleared lots that are still empty
#PLUTO owner type: C = city, X = fully tax exempt (often public or non-profit), O = other public, M = mixed city & private, P or blank = private
owner_names = {
    "C": "City",
    "X": "Tax-exempt (public / non-profit)",
    "O": "Other public",
    "M": "Mixed city & private",
    "P": "Private",
}

empty_lots = cleared_single[still_empty].copy()
empty_lots["owner_2026"] = empty_lots["OwnerType_2026"].map(owner_names).fillna("Private (blank)")

q2_owner = empty_lots["owner_2026"].value_counts()
q2_owner.to_csv("data/tables/q2_vacant_owner.csv")

print(q2_owner)

# %%
#longer view: 2011 housing lots (land use 01-04) that are vacant or parking in 2026, matched by BBL
res_11_26 = p11[["BBL", "siz", "LandUse", "UnitsRes"]].merge(p26[["BBL", "LandUse"]], on = "BBL", suffixes = ("_2011", "_2026"))

res_to_empty = res_11_26[
    res_11_26["LandUse_2011"].isin(["01", "02", "03", "04"])
    & res_11_26["LandUse_2026"].isin(["10", "11"])
]

print(len(res_to_empty), "housing lots in 2011 are vacant or parking in 2026,", (res_to_empty["siz"] == "yes").sum(), "in the zone")
print("homes on them in 2011:", res_to_empty["UnitsRes"].sum())

# %% [markdown]
# ## Q3: Low density vs higher density, inside and outside the zone
# Comparing the mix of housing types inside the zone with the rest of CD14 shows whether denser housing is growing in the flood zone or away from it.

# %%
#units by housing type outside the zone
p11_type_units_out = p11_out.groupby("housing_type")["UnitsRes"].sum()
p13_type_units_out = p13_out.groupby("housing_type")["UnitsRes"].sum()
p26_type_units_out = p26_out.groupby("housing_type")["UnitsRes"].sum()

# %%
#putting inside (from earlier) and outside side by side
density = pd.DataFrame({
    "in 2011": p11_type_units,
    "in 2013": p13_type_units,
    "in 2026": p26_type_units,
    "out 2011": p11_type_units_out,
    "out 2013": p13_type_units_out,
    "out 2026": p26_type_units_out,
}).fillna(0)

#vacant land has no units, dropping that row
density = density.drop("Vacant land")

density

# %%
#the same table as a share of units in each column (each column adds to 100%)
density_share = (100 * density / density.sum()).round(1)

density_share

# %%
#saving both tables in one csv, units first then shares
#add_suffix puts " %" on the end of every column name in the share table
density_out = density.join(density_share.add_suffix(" %"))
density_out["in change 2013-26"] = density_out["in 2026"] - density_out["in 2013"]
density_out["out change 2013-26"] = density_out["out 2026"] - density_out["out 2013"]

density_out.to_csv("data/tables/q3_density_in_out.csv")

density_out

# %%
#lots by housing type, inside and outside the zone
p11_type_lots_out = p11_out["housing_type"].value_counts()
p13_type_lots_out = p13_out["housing_type"].value_counts()
p26_type_lots_out = p26_out["housing_type"].value_counts()

p11_type_lots = p11_siz["housing_type"].value_counts()
p13_type_lots = p13_siz["housing_type"].value_counts()
p26_type_lots = p26_siz["housing_type"].value_counts()

density_lots = pd.DataFrame({
    "in 2011": p11_type_lots,
    "in 2013": p13_type_lots,
    "in 2026": p26_type_lots,
    "out 2011": p11_type_lots_out,
    "out 2013": p13_type_lots_out,
    "out 2026": p26_type_lots_out,
}).fillna(0).astype(int)

density_lots.to_csv("data/tables/q3_lots_in_out.csv")

density_lots

# %%
#average units per housing lot (land use 01-04), inside and outside
p11_res = p11[p11["LandUse"].isin(["01", "02", "03", "04"])]
p13_res = p13[p13["LandUse"].isin(["01", "02", "03", "04"])]
p26_res = p26[p26["LandUse"].isin(["01", "02", "03", "04"])]

print("2011 in:", round(p11_res[p11_res["siz"] == "yes"]["UnitsRes"].mean(), 2), " out:", round(p11_res[p11_res["siz"] == "no"]["UnitsRes"].mean(), 2))
print("2013 in:", round(p13_res[p13_res["siz"] == "yes"]["UnitsRes"].mean(), 2), " out:", round(p13_res[p13_res["siz"] == "no"]["UnitsRes"].mean(), 2))
print("2026 in:", round(p26_res[p26_res["siz"] == "yes"]["UnitsRes"].mean(), 2), " out:", round(p26_res[p26_res["siz"] == "no"]["UnitsRes"].mean(), 2))

# %% [markdown]
# ### New buildings since the storm
# `YearBuilt` in 2026 PLUTO. Note: YearBuilt is an estimate in PLUTO and a rebuilt house sometimes keeps its old year, so this is a minimum.

# %%
#2026 lots with a building built in 2013 or later that has homes
new_build = p26[(p26["YearBuilt"] >= 2013) & (p26["UnitsRes"] > 0)]

print(len(new_build), "lots,", new_build["UnitsRes"].sum(), "units")

# %%
#new units by housing type and zone
new_units = new_build.groupby(["housing_type", "siz"])["UnitsRes"].sum().unstack().fillna(0)
new_lots = new_build.groupby(["housing_type", "siz"]).size().unstack().fillna(0)

q3_new = new_units.add_suffix(" units").join(new_lots.add_suffix(" lots"))
q3_new = q3_new.rename(columns = {"yes units": "in zone units", "no units": "outside units", "yes lots": "in zone lots", "no lots": "outside lots"})

q3_new.to_csv("data/tables/q3_new_construction.csv")

q3_new

# %%
#share of new units that were built inside the flood zone
new_in = new_build[new_build["siz"] == "yes"]["UnitsRes"].sum()
new_all = new_build["UnitsRes"].sum()

print("new units in the zone:", new_in, "of", new_all, "=", round(100 * new_in / new_all, 1), "%")

# %%
#new units per year, inside and outside the zone
print(new_build.groupby(["YearBuilt", "siz"])["UnitsRes"].sum().unstack().fillna(0))

# %% [markdown]
# ## Checking with other data
# PLUTO is a tax record, so the main numbers are checked against three other sources. Each one is used only for the question it can answer:
# 
# | Source | What it is | What it checks |
# |---|---|---|
# | **NYCHA Development Data Book** (2025) + **NYCHA Residential Addresses** | NYCHA's own apartment count for each development, and which tax lot each building is on | Whether PLUTO's unit counts on public housing are right (Redfern is NYCHA) |
# | **Census 2010 and 2020** housing units by block | A full count of every housing unit, taken before (Apr 2010) and after (Apr 2020) the storm | Whether PLUTO's totals and the change in the zone are believable |
# | **DCP Housing Database** (26Q2) | Every DOB new building, demolition and alteration job since 2010, with units and completion dates | The 2013-26 change, post-storm demolitions, Breezy Point, and FEMA flood zones |
# 
# Not used:
# - **ACS 5-year estimates**: they come from a survey sample, and the margins of error are too wide for a zone this size.
# - **Census vacancy (occupied vs. vacant)**: the Census API now needs a key, and Rockaway's many summer homes count as "vacant", which would blur any storm effect.

# %%
#raw downloads go in their own folder, each file is only downloaded if it isn't there yet
import urllib.request

Path("data/external").mkdir(exist_ok = True)

# %%
#NYCHA Development Data Book (NYC Open Data evjd-dqpz), one row per development
ddb_file = Path("data/external/nycha_ddb.csv")

if not ddb_file.exists():
    urllib.request.urlretrieve("https://data.cityofnewyork.us/resource/evjd-dqpz.csv?%24limit=5000", ddb_file)

# %%
#NYCHA Residential Addresses (NYC Open Data 3ub5-4ph8), which tax lot each NYCHA building is on, Queens CD14 only
addr_file = Path("data/external/nycha_addresses_cd14.csv")

if not addr_file.exists():
    urllib.request.urlretrieve("https://data.cityofnewyork.us/resource/3ub5-4ph8.csv?%24where=borough=%27QUEENS%27%20AND%20community_district=%2714%27&%24limit=5000", addr_file)

# %%
#DCP Housing Database project level files (NYC Open Data br6q-ssj3), CD14 only (community district 414)
hdb_file = Path("data/external/hdb_cd14.csv")

if not hdb_file.exists():
    urllib.request.urlretrieve("https://data.cityofnewyork.us/resource/br6q-ssj3.csv?%24where=commntydst=%27414%27&%24limit=50000", hdb_file)

# %%
#DCP Housing Database by 2020 Census Block (NYC Open Data 8zyi-kxay), has the 2020 Census housing units (cenunits20) and block shapes
#all of Queens: block IDs that start with 4
blocks_20_file = Path("data/external/hdb_blocks_queens.geojson")

if not blocks_20_file.exists():
    urllib.request.urlretrieve("https://data.cityofnewyork.us/resource/8zyi-kxay.geojson?%24where=bctcb2020%3E=40000000000%20AND%20bctcb2020%3C50000000000&%24limit=50000", blocks_20_file)

# %%
#Census 2010 blocks with population and housing units (Census TIGER/Line "POPHU" file for New York State, about 190 MB)
blocks_10_file = Path("data/external/tabblock2010_36_pophu.zip")

if not blocks_10_file.exists():
    urllib.request.urlretrieve("https://www2.census.gov/geo/tiger/TIGER2010BLKPOPHU/tabblock2010_36_pophu.zip", blocks_10_file)

# %% [markdown]
# ### Check 1: NYCHA apartment counts vs PLUTO

# %%
#loading the data book and keeping Queens CD14 (the column name has a typo in the original data)
ddb = pd.read_csv(ddb_file)

ddb14 = ddb[(ddb["borough"] == "QUEENS") & (pd.to_numeric(ddb["community_distirct"], errors = "coerce") == 14)].copy()

#apartment counts are text with commas like "1,395", turning them into numbers
ddb14["apartments"] = ddb14["total_number_of_apartments"].astype(str).str.replace(",", "").astype(int)

print(ddb14[["development", "apartments", "number_of_residential_bldgs", "data_as_of"]])

# %%
#which tax lots each development is on
nycha_addr = pd.read_csv(addr_file)

nycha_lots = nycha_addr[["development", "borough_block_lot"]].drop_duplicates()
nycha_lots = nycha_lots.rename(columns = {"borough_block_lot": "BBL"})

print(nycha_lots)

# %%
#Ocean Bay Apartments (Bayside) moved to private management (PACT/RAD) in 2016, so it isn't in the address list
#its two lots are owned by OCEAN BAY RAD LLC in 2026 PLUTO
bayside = p26[p26["OwnerName"] == "OCEAN BAY RAD LLC"][["BBL"]].copy()
bayside["development"] = "OCEAN BAY APARTMENTS (BAYSIDE)"

nycha_lots = pd.concat([nycha_lots, bayside])

print(bayside)

# %%
#adding up PLUTO units on each development's lots, for each year
nycha_11 = nycha_lots.merge(p11[["BBL", "UnitsRes"]], on = "BBL").groupby("development")["UnitsRes"].sum()
nycha_13 = nycha_lots.merge(p13[["BBL", "UnitsRes"]], on = "BBL").groupby("development")["UnitsRes"].sum()
nycha_26 = nycha_lots.merge(p26[["BBL", "UnitsRes"]], on = "BBL").groupby("development")["UnitsRes"].sum()

# %%
#side by side, only developments that are in the data book (drops the small scattered FHA houses)
nycha_check = pd.DataFrame({
    "NYCHA data book": ddb14.set_index("development")["apartments"],
    "PLUTO 2011": nycha_11,
    "PLUTO 2013": nycha_13,
    "PLUTO 2026": nycha_26,
})

nycha_check = nycha_check.dropna(subset = ["NYCHA data book"])

nycha_check["PLUTO 2011 minus data book"] = nycha_check["PLUTO 2011"] - nycha_check["NYCHA data book"]
nycha_check["PLUTO 2013 minus data book"] = nycha_check["PLUTO 2013"] - nycha_check["NYCHA data book"]
nycha_check["PLUTO 2026 minus data book"] = nycha_check["PLUTO 2026"] - nycha_check["NYCHA data book"]

#total row
nycha_check.loc["Total"] = nycha_check.sum()

nycha_check.to_csv("data/tables/ext_nycha_vs_pluto.csv")

nycha_check

# %% [markdown]
# Every NYCHA development in CD14 matches the data book exactly in all three PLUTO years, **except Redfern in 2011 (+3,120) and 2013 (+1,208)**.
# So Redfern's drop from 3,724 to 604 is a correction to PLUTO's records, not housing lost in the storm. It stays in the "as recorded" numbers, and this table is the evidence for treating it as record-only.

# %% [markdown]
# ### Check 2: Census housing units vs PLUTO
# A census block counts as in CD14 (or in the zone) if the block's inside point falls in it.

# %%
#2010 blocks, Queens is county 081
blocks_10 = gpd.read_file("zip://" + str(blocks_10_file), where = "COUNTYFP10 = '081'")
blocks_10 = blocks_10.to_crs("EPSG:2263")

print(len(blocks_10), "Queens blocks in 2010")

# %%
#2020 blocks, cenunits20 is text so turning it into a number
blocks_20 = gpd.read_file(blocks_20_file)
blocks_20 = blocks_20.to_crs("EPSG:2263")
blocks_20["cenunits20"] = blocks_20["cenunits20"].astype(float)

print(len(blocks_20), "Queens blocks in 2020")

# %%
#keeping blocks whose inside point is in CD14
cd14 = qn14.union_all()

blocks_10 = blocks_10[blocks_10.representative_point().within(cd14)].copy()
blocks_20 = blocks_20[blocks_20.representative_point().within(cd14)].copy()

print(len(blocks_10), "CD14 blocks in 2010,", len(blocks_20), "in 2020")

# %%
#zone flag for each block, same center rule as siz_center
blocks_10["siz_center"] = blocks_10.representative_point().within(zone).map({True: "yes", False: "no"})
blocks_20["siz_center"] = blocks_20.representative_point().within(zone).map({True: "yes", False: "no"})

# %%
#Census housing units, total and in the zone
census_10 = blocks_10["HOUSING10"].sum()
census_10_siz = blocks_10[blocks_10["siz_center"] == "yes"]["HOUSING10"].sum()

census_20 = blocks_20["cenunits20"].sum()
census_20_siz = blocks_20[blocks_20["siz_center"] == "yes"]["cenunits20"].sum()

print("Census 2010:", census_10, "total,", census_10_siz, "in zone")
print("Census 2020:", census_20, "total,", census_20_siz, "in zone")

# %%
#PLUTO totals for CD14, from the start of the notebook
print("PLUTO 2011:", p11_units)
print("PLUTO 2026:", p26_units)

# %%
#Redfern's extra units in PLUTO 2011 compared to the NYCHA data book
redfern_extra_11 = nycha_check.loc["REDFERN", "PLUTO 2011 minus data book"]

print(redfern_extra_11)

# %%
#Census 2010 (April 2010) vs PLUTO 2011, for all of CD14
census_vs_pluto_11 = pd.DataFrame({
    "housing units": [
        census_10,
        p11_units,
        p11_units - census_10,
        p11_units - census_10 - redfern_extra_11,
    ]
}, index = [
    "Census 2010",
    "PLUTO 2011 as recorded",
    "PLUTO minus Census",
    "PLUTO minus Census, if Redfern had its data book count (reference only)",
])

census_vs_pluto_11["% of Census"] = (100 * census_vs_pluto_11["housing units"] / census_10).round(1)

census_vs_pluto_11.to_csv("data/tables/ext_census_vs_pluto_2011.csv")

census_vs_pluto_11

# %% [markdown]
# Only the CD14 total is compared here. Comparing the zone alone doesn't work: several large apartment complexes sit on the zone edge (Ocean Bay, Seagirt Ave). Their lot center falls outside the zone, but the smaller census blocks they cover fall inside it.
# In-zone vs. outside numbers are only used *within* one source below (Census 2010 vs. 2020 both use the block rule).

# %% [markdown]
# ### Check 3: DCP Housing Database
# Each row is one DOB job. `classainit` = homes before the job, `classaprop` = homes after, `classanet` = the change.
# Only **completed** jobs (`job_status` = "5. Completed Construction") count as built or demolished.

# %%
#loading the jobs and turning the date columns into real dates
hdb = pd.read_csv(hdb_file)

hdb["datecomplt"] = pd.to_datetime(hdb["datecomplt"])
hdb["datefiled"] = pd.to_datetime(hdb["datefiled"])

print(len(hdb), "jobs")
print(hdb["job_status"].value_counts())

# %%
#making points from latitude and longitude
hdb = gpd.GeoDataFrame(
    hdb,
    geometry = gpd.points_from_xy(hdb["longitude"], hdb["latitude"]),
    crs = "EPSG:4326",
).to_crs("EPSG:2263")

#is the job inside the zone
hdb["siz"] = hdb.within(zone).map({True: "yes", False: "no"})

print(hdb["siz"].value_counts())

# %%
#only completed jobs
hdb_done = hdb[hdb["job_status"] == "5. Completed Construction"].copy()

print(len(hdb_done), "completed jobs")
print(hdb_done.groupby("job_type")["classanet"].sum())

# %% [markdown]
# **Census change 2010-20 vs. Housing Database completions in the same 10 years.** If both sources are right, the homes completed minus the homes demolished from Apr 2010 to Mar 2020 should be close to the Census change.

# %%
#completed jobs between the two census days
hdb_10_20 = hdb_done[(hdb_done["datecomplt"] >= "2010-04-01") & (hdb_done["datecomplt"] < "2020-04-01")]

hdb_10_20_all = hdb_10_20["classanet"].sum()
hdb_10_20_siz = hdb_10_20[hdb_10_20["siz"] == "yes"]["classanet"].sum()

print("Housing Database net 2010-20:", hdb_10_20_all, "total,", hdb_10_20_siz, "in zone")

# %%
census_change = pd.DataFrame({
    "Census change 2010-20": [census_20 - census_10, census_20_siz - census_10_siz, (census_20 - census_20_siz) - (census_10 - census_10_siz)],
    "Housing Database net completions": [hdb_10_20_all, hdb_10_20_siz, hdb_10_20_all - hdb_10_20_siz],
}, index = ["CD14 total", "In zone", "Outside zone"])

census_change["difference"] = census_change["Census change 2010-20"] - census_change["Housing Database net completions"]

census_change.to_csv("data/tables/ext_census_change_vs_hdb.csv")

census_change

# %%
#Census 2020 plus completions after Census day gives an estimate for today, to compare with PLUTO 2026 (CD14 total)
hdb_since_20 = hdb_done[hdb_done["datecomplt"] >= "2020-04-01"]

est_26 = census_20 + hdb_since_20["classanet"].sum()

print("Census 2020 + completions since:", est_26)
print("PLUTO 2026:                     ", p26_units)
print("PLUTO minus estimate:           ", p26_units - est_26, "(", round(100 * (p26_units - est_26) / est_26, 1), "% )")

# %% [markdown]
# **Housing Database vs. PLUTO, 2013-26.** PLUTO's building-change number (record-only changes set aside) should line up with homes actually completed and demolished.

# %%
#completed jobs from 2013 on
hdb_since_13 = hdb_done[hdb_done["datecomplt"] >= "2013-01-01"]

hdb_13_26_siz = hdb_since_13[hdb_since_13["siz"] == "yes"]["classanet"].sum()
hdb_13_26_out = hdb_since_13[hdb_since_13["siz"] == "no"]["classanet"].sum()

hdb_vs_pluto = pd.DataFrame({
    "units in zone 2013-26": [net_13_26, record_only_13_26, building_13_26, hdb_13_26_siz]
}, index = [
    "PLUTO as recorded",
    "PLUTO record-only part",
    "PLUTO building change (record-only set aside)",
    "Housing Database: net completed units",
])

hdb_vs_pluto.to_csv("data/tables/ext_hdb_vs_pluto_13_26.csv")

hdb_vs_pluto

# %%
#net completed units per year, inside and outside the zone
hdb_by_year = hdb_since_13.groupby([hdb_since_13["datecomplt"].dt.year, "siz"])["classanet"].sum().unstack().fillna(0)

hdb_by_year = hdb_by_year.rename(columns = {"yes": "in zone", "no": "outside zone"})
hdb_by_year.index.name = "year completed"

hdb_by_year.to_csv("data/tables/ext_hdb_by_year.csv")

hdb_by_year

# %%
#by job type since 2013, inside and outside the zone
print(hdb_since_13.groupby(["job_type", "siz"])["classanet"].sum().unstack())

# %% [markdown]
# **Post-storm demolitions.** Housing Database demolitions filed between the storm and the end of 2014 and later completed, next to the DOB filings from earlier.

# %%
#completed demolitions filed from the storm to the end of 2014
hdb_demo = hdb_done[
    (hdb_done["job_type"] == "Demolition")
    & (hdb_done["datefiled"] >= "2012-10-29")
    & (hdb_done["datefiled"] <= "2014-12-31")
]

#classainit = homes in the building before it was torn down
hdb_demo_units = hdb_demo["classainit"].sum()
hdb_demo_units_siz = hdb_demo[hdb_demo["siz"] == "yes"]["classainit"].sum()
hdb_demo_units_breezy = hdb_demo[hdb_demo["bbl"].isin(breezy)]["classainit"].sum()

print("Housing Database:", hdb_demo_units, "homes,", hdb_demo_units_siz, "in zone,", hdb_demo_units_breezy, "Breezy Point")
print("DOB filings:     ", dob_homes, "homes,", dob_homes_siz, "in zone,", dob_homes_breezy, "Breezy Point")

# %% [markdown]
# The Housing Database counts fewer demolitions than the DOB filings. It keeps only jobs marked as completed and counts only Class A (permanent) homes, while the DOB filings also include permits that were never signed off.
# So **about 225 to 250 homes were demolished after the storm** is the range the two sources support. On the Breezy Point co-op lots the two sources agree exactly (132 homes).

# %% [markdown]
# **Breezy Point.** PLUTO shows almost no change on the 3 co-op lots, but the Housing Database has one job per house.

# %%
#jobs on the Breezy Point co-op lots, completed since 2013
breezy_jobs = hdb_since_13[hdb_since_13["bbl"].isin(breezy)]

breezy_table = breezy_jobs.groupby("job_type").agg(
    jobs = ("job_number", "count"),
    homes_before = ("classainit", "sum"),
    homes_after = ("classaprop", "sum"),
    net = ("classanet", "sum"),
)

breezy_table.to_csv("data/tables/ext_breezy_point_jobs.csv")

breezy_table

# %%
#new houses on the co-op lots by year completed
print(breezy_jobs[breezy_jobs["job_type"] == "New Building"].groupby(breezy_jobs["datecomplt"].dt.year).size())

# %% [markdown]
# **FEMA flood zones (Q3).** The Housing Database flags each job against FEMA's flood maps: `pl_firm07` = in the 1% annual chance floodplain on the 2007 map (the one in force during Sandy), `pl_pfirm15` = in the 1% floodplain on the 2015 preliminary map (the one the city uses for planning).
# This shows how much new housing went into areas that are mapped as flood hazard today, not only areas that flooded in 2012.

# %%
#new buildings completed since 2013, classaprop = homes in the new building
nb_since_13 = hdb_since_13[hdb_since_13["job_type"] == "New Building"]

nb_all = nb_since_13["classaprop"].sum()
nb_siz = nb_since_13[nb_since_13["siz"] == "yes"]["classaprop"].sum()
nb_firm07 = nb_since_13[nb_since_13["pl_firm07"] == 1]["classaprop"].sum()
nb_pfirm15 = nb_since_13[nb_since_13["pl_pfirm15"] == 1]["classaprop"].sum()

print(nb_all, nb_siz, nb_firm07, nb_pfirm15)

# %%
#jobs still in the pipeline (filed, approved or permitted, not yet completed or withdrawn)
pipeline = hdb[hdb["job_status"].isin(["1. Filed Application", "2. Approved Application", "3. Permitted for Construction"])]
pipeline_nb = pipeline[pipeline["job_type"] == "New Building"]

pipe_all = pipeline_nb["classaprop"].sum()
pipe_siz = pipeline_nb[pipeline_nb["siz"] == "yes"]["classaprop"].sum()
pipe_firm07 = pipeline_nb[pipeline_nb["pl_firm07"] == 1]["classaprop"].sum()
pipe_pfirm15 = pipeline_nb[pipeline_nb["pl_pfirm15"] == 1]["classaprop"].sum()

print(pipe_all, pipe_siz, pipe_firm07, pipe_pfirm15)

# %%
flood_new = pd.DataFrame({
    "New buildings completed 2013-26": [nb_all, nb_siz, nb_firm07, nb_pfirm15],
    "In the pipeline (not yet built)": [pipe_all, pipe_siz, pipe_firm07, pipe_pfirm15],
}, index = [
    "All new homes in CD14",
    "In Sandy inundation zone",
    "In 2007 FEMA 1% floodplain",
    "In 2015 preliminary FEMA 1% floodplain",
])

flood_new["completed %"] = (100 * flood_new["New buildings completed 2013-26"] / nb_all).round(1)
flood_new["pipeline %"] = (100 * flood_new["In the pipeline (not yet built)"] / pipe_all).round(1)

flood_new.to_csv("data/tables/ext_hdb_flood_zone_new_units.csv")

flood_new

# %%
#new homes completed since 2013 by building size, in the 2015 floodplain or not
#1-2 homes is a house, 3 or more is a multi-family building
nb_since_13 = nb_since_13.copy()
nb_since_13["size"] = "3+ homes"
nb_since_13.loc[nb_since_13["classaprop"] <= 2, "size"] = "1-2 homes"

print(nb_since_13.groupby(["size", "pl_pfirm15"], dropna = False)["classaprop"].agg(["count", "sum"]))

# %% [markdown]
# ## Summary table

# %%
#putting all the numbers into one table, 2011 is the starting point so its flood loss is 0
summary = pd.DataFrame({
    "2011": [p11_parcels, p11_parcels_siz, p11_units, p11_units_siz, 0, 0],
    "2013": [p13_parcels, p13_parcels_siz, p13_units, p13_units_siz, lost_lots_13, lost_units_13],
    "2026": [p26_parcels, p26_parcels_siz, p26_units, p26_units_siz, lost_lots_26, lost_units_26],
}, index = [
    "parcels (total)",
    "parcels in siz",
    "residential units (total)",
    "residential units in siz",
    "flood loss: lots",
    "flood loss: residential units",
])

summary

# %%
#adding the outside zone numbers to the summary
summary.loc["parcels outside siz"] = [len(p11_out), len(p13_out), len(p26_out)]
summary.loc["residential units outside siz"] = [p11_units_out, p13_units_out, p26_units_out]

summary

# %%
#adding columns for the change between years
summary["change 2011-13"] = summary["2013"] - summary["2011"]
summary["change 2013-26"] = summary["2026"] - summary["2013"]
summary["change 2011-26"] = summary["2026"] - summary["2011"]

summary

# %%
#saving the summary table as a csv in the tables folder
summary.to_csv("data/tables/summary_table.csv")

# %% [markdown]
# ## Saving the flagged parcels
# The `siz` and `landuse_name` columns only exist while this notebook is open, so they are saved here for 03 to use.

# %%
#saving each year with the new siz and landuse_name columns
p11.to_parquet("data/processed/p11_flagged.parquet")
p13.to_parquet("data/processed/p13_flagged.parquet")
p26.to_parquet("data/processed/p26_flagged.parquet")

# %%
#checking the new columns are in the saved file
check = gpd.read_parquet("data/processed/p26_flagged.parquet")

print(check[["BBL", "siz", "landuse_name"]].head())

# %% [markdown]
# ## Saving layers for QGIS
# Everything goes in one GeoPackage (`data/map_data/lot_change.gpkg`) with several layers. All layers are in EPSG:2263, the same as PLUTO.

# %%
#deleting the old file first so re-running doesn't leave old layers behind
gpkg = Path("data/map_data/lot_change.gpkg")
gpkg.unlink(missing_ok = True)

# %%
#starting from the 2026 lots
lots_2026 = p26[["BBL", "Address", "siz", "siz_center", "LandUse", "landuse_name", "housing_type", "UnitsRes", "BldgArea", "NumBldgs", "YearBuilt", "OwnerType", "geometry"]].rename(columns = {
    "LandUse": "landuse_2026",
    "landuse_name": "landuse_name_2026",
    "housing_type": "housing_type_2026",
    "UnitsRes": "u26",
    "BldgArea": "bldgarea_2026",
    "NumBldgs": "numbldgs_2026",
})

#adding 2011 and 2013 info by BBL
lots_2026 = lots_2026.merge(
    p11[["BBL", "LandUse", "landuse_name", "UnitsRes", "BldgArea", "NumBldgs"]].rename(columns = {
        "LandUse": "landuse_2011", "landuse_name": "landuse_name_2011", "UnitsRes": "u11", "BldgArea": "bldgarea_2011", "NumBldgs": "numbldgs_2011"}),
    on = "BBL", how = "left")

lots_2026 = lots_2026.merge(
    p13[["BBL", "LandUse", "UnitsRes"]].rename(columns = {"LandUse": "landuse_2013", "UnitsRes": "u13"}),
    on = "BBL", how = "left")

print(lots_2026.head())

# %%
#unit change 2011 to 2026, and the same record-only rule
lots_2026["change_11_26"] = lots_2026["u26"] - lots_2026["u11"]
lots_2026["area_change"] = (lots_2026["bldgarea_2026"] - lots_2026["bldgarea_2011"]).abs() / lots_2026["bldgarea_2011"]

lots_2026["record_only"] = (
    (lots_2026["change_11_26"] != 0)
    & (lots_2026["numbldgs_2026"] == lots_2026["numbldgs_2011"])
    & (lots_2026["area_change"] <= 0.05)
)

# %%
#flags from the DOB and cleared lot steps
lots_2026["dob_demo"] = lots_2026["BBL"].isin(dob_post["BBL"])
lots_2026["cleared"] = lots_2026["BBL"].isin(cleared_lots["BBL"])
lots_2026["new_since_2013"] = (lots_2026["YearBuilt"] >= 2013) & (lots_2026["u26"] > 0)

# %%
#one category per lot for the map, later lines overwrite earlier ones
lots_2026["change_cat"] = "No change"
lots_2026.loc[lots_2026["change_11_26"] > 0, "change_cat"] = "Gained units"
lots_2026.loc[lots_2026["change_11_26"] < 0, "change_cat"] = "Lost units"
lots_2026.loc[lots_2026["record_only"], "change_cat"] = "Record-only change"
lots_2026.loc[lots_2026["cleared"] & lots_2026["landuse_2026"].isin(["01", "02", "03", "04"]), "change_cat"] = "Cleared, rebuilt"
lots_2026.loc[lots_2026["cleared"] & lots_2026["landuse_2026"].isin(["10", "11"]), "change_cat"] = "Cleared, still vacant/parking"
lots_2026.loc[lots_2026["u11"].isna(), "change_cat"] = "New lot since 2011"

print(lots_2026["change_cat"].value_counts())

# %%
#dropping the helper column and saving
lots_2026 = lots_2026.drop(columns = ["area_change"])
lots_2026.to_file(gpkg, layer = "lots_2026", driver = "GPKG")

# %%
#cleared lots with their 2011 shape and 2026 status, so renumbered lots still show up
cleared_layer = cleared_lots.merge(
    cleared_26[["BBL", "BBL_2026", "LandUse_2026", "UnitsRes_2026", "OwnerType_2026", "status_2026"]],
    on = "BBL",
    how = "left",
)

cleared_layer.to_file(gpkg, layer = "cleared_lots_2011", driver = "GPKG")

print(len(cleared_layer))

# %%
#2011 lots that lost units by 2013, with their 2011 shape
lost_layer = p11[["BBL", "Address", "siz", "landuse_name", "geometry"]].merge(
    lost[["BBL", "u11", "u13", "u26", "loss", "recovered", "still_lost", "record_only", "status"]],
    on = "BBL",
)

lost_layer.to_file(gpkg, layer = "lost_lots_11_13", driver = "GPKG")

print(len(lost_layer))

# %%
#DOB demolitions as points, some filings have no coordinates so they are left out of this layer
dob_points = dob_post[dob_post["gis_latitude"].notna()].copy()

dob_points = gpd.GeoDataFrame(
    dob_points,
    geometry = gpd.points_from_xy(dob_points["gis_longitude"], dob_points["gis_latitude"]),
    crs = "EPSG:4326",
).to_crs("EPSG:2263")

dob_points = dob_points.drop(columns = ["date"])
dob_points.to_file(gpkg, layer = "dob_demolitions_12_14", driver = "GPKG")

print(len(dob_points), "of", len(dob_post), "filings have coordinates")

# %%
#new buildings since 2013 as points, size them by UnitsRes in QGIS
new_points = new_build[["BBL", "Address", "siz", "housing_type", "UnitsRes", "YearBuilt", "geometry"]].copy()
new_points["geometry"] = new_points.representative_point()

new_points.to_file(gpkg, layer = "new_buildings_since_2013", driver = "GPKG")

# %%
#the zone and the CD14 boundary
siz14.to_file(gpkg, layer = "inundation_zone", driver = "GPKG")
qn14.to_file(gpkg, layer = "cd14_boundary", driver = "GPKG")

# %%
#Housing Database jobs completed since 2013, plus post-storm demolitions, as points
hdb_layer = hdb_done[(hdb_done["datecomplt"] >= "2013-01-01") | (hdb_done["job_number"].isin(hdb_demo["job_number"]))]

hdb_layer = hdb_layer[["job_number", "job_type", "job_status", "bbl", "addressnum", "addressst", "datefiled", "datecomplt",
                       "classainit", "classaprop", "classanet", "pl_firm07", "pl_pfirm15", "siz", "geometry"]].copy()

hdb_layer.to_file(gpkg, layer = "hdb_jobs_since_2013", driver = "GPKG")

print(len(hdb_layer))

# %%
#Census blocks with housing units, 2010 and 2020 are different block shapes so they are two layers
blocks_10[["BLOCKID10", "HOUSING10", "POP10", "siz_center", "geometry"]].to_file(gpkg, layer = "census_blocks_2010", driver = "GPKG")
blocks_20[["bctcb2020", "cenunits20", "siz_center", "geometry"]].to_file(gpkg, layer = "census_blocks_2020", driver = "GPKG")

# %%
#checking every layer reads back with the right CRS (2263)
check_lots = gpd.read_file(gpkg, layer = "lots_2026")
check_cleared = gpd.read_file(gpkg, layer = "cleared_lots_2011")
check_lost = gpd.read_file(gpkg, layer = "lost_lots_11_13")
check_dob = gpd.read_file(gpkg, layer = "dob_demolitions_12_14")
check_new = gpd.read_file(gpkg, layer = "new_buildings_since_2013")
check_zone = gpd.read_file(gpkg, layer = "inundation_zone")
check_cd = gpd.read_file(gpkg, layer = "cd14_boundary")

print("lots_2026:", len(check_lots), check_lots.crs.to_epsg())
print("cleared_lots_2011:", len(check_cleared), check_cleared.crs.to_epsg())
print("lost_lots_11_13:", len(check_lost), check_lost.crs.to_epsg())
print("dob_demolitions_12_14:", len(check_dob), check_dob.crs.to_epsg())
print("new_buildings_since_2013:", len(check_new), check_new.crs.to_epsg())
print("inundation_zone:", len(check_zone), check_zone.crs.to_epsg())
print("cd14_boundary:", len(check_cd), check_cd.crs.to_epsg())

check_hdb = gpd.read_file(gpkg, layer = "hdb_jobs_since_2013")
check_b10 = gpd.read_file(gpkg, layer = "census_blocks_2010")
check_b20 = gpd.read_file(gpkg, layer = "census_blocks_2020")

print("hdb_jobs_since_2013:", len(check_hdb), check_hdb.crs.to_epsg())
print("census_blocks_2010:", len(check_b10), check_b10.crs.to_epsg())
print("census_blocks_2020:", len(check_b20), check_b20.crs.to_epsg())


