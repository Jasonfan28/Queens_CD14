#03_mapping

# %% [markdown]
# Using claude to help create quick maps to do some rudementary analysis before moving this over to QGIS to create the actual map deliverables and analysis. I find it faster to let claude make quick folium or plotly maps so I get a better idea of what type of maps and analysis I want to make in QGIS. 

# %% [markdown]
# ## Imports

# %%
#geopandas for the map layers, pandas for the tables
import geopandas as gpd
import pandas as pd

#folium makes interactive web maps (zoom, pan, hover) on top of a basemap
import folium

#os lets us make a folder to save the maps in
import os

# %% [markdown]
# ## Loading the map layers
# The `_flagged` files were saved at the end of 02. They have the `siz` (yes/no) and `landuse_name` columns.

# %%
#parcels for each year, with the siz and landuse_name columns from 02
p11 = gpd.read_parquet("data/processed/p11_flagged.parquet")
p13 = gpd.read_parquet("data/processed/p13_flagged.parquet")
p26 = gpd.read_parquet("data/processed/p26_flagged.parquet")

print(p26[["BBL", "siz", "landuse_name"]].head())

# %%
#the Sandy inundation zone inside CD14, and the CD14 boundary
siz14 = gpd.read_parquet("data/processed/siz14.parquet")
qn14  = gpd.read_parquet("data/processed/qn14.parquet")

# %%
#the tables from 02, these are for the charts later
#index_col=0 makes the first column (the row names) the index again
summary     = pd.read_csv("data/tables/summary_table.csv", index_col=0)
landuse_siz = pd.read_csv("data/tables/landuse_siz.csv", index_col=0)

summary

# %% [markdown]
# ## Getting the layers ready for the web
# Web maps use latitude/longitude (EPSG:4326), but our data is in NY State Plane feet (EPSG:2263), so every layer gets converted.
# 
# Each year has ~15,000 parcels, and that much detail makes the map slow. So two things shrink it first:
# - keep only the columns the map uses
# - `simplify(1)` takes out points that change the shape by less than 1 foot, which you can't see on screen

# %%
#filling in missing addresses so the hover box doesn't say "null"
p11["Address"] = p11["Address"].fillna("No address")
p13["Address"] = p13["Address"].fillna("No address")
p26["Address"] = p26["Address"].fillna("No address")

# %%
#keeping only the columns the maps need
map_columns = ["BBL", "Address", "landuse_name", "UnitsRes", "siz", "geometry"]

p11_web = p11[map_columns].copy()
p13_web = p13[map_columns].copy()
p26_web = p26[map_columns].copy()

# %%
#simplifying the shapes (1 foot), while they are still in feet
p11_web["geometry"] = p11_web.simplify(1)
p13_web["geometry"] = p13_web.simplify(1)
p26_web["geometry"] = p26_web.simplify(1)

# %%
#converting to latitude/longitude for the web map
p11_web = p11_web.to_crs(4326)
p13_web = p13_web.to_crs(4326)
p26_web = p26_web.to_crs(4326)

# %%
#rounding the corner points to 6 decimal places (about 10 cm), this makes the map files much smaller
p11_web["geometry"] = p11_web.set_precision(0.000001)
p13_web["geometry"] = p13_web.set_precision(0.000001)
p26_web["geometry"] = p26_web.set_precision(0.000001)

# %%
#the zone is very detailed, so it is simplified more (5 feet) before converting
zone_web = siz14.dissolve()
zone_web["geometry"] = zone_web.simplify(5)
zone_web = zone_web.to_crs(4326)

#the district boundary
qn14_web = qn14.to_crs(4326)

# %%
#the corners of the district, so each map opens zoomed to CD14
#folium wants them as [[south, west], [north, east]]
west, south, east, north = qn14_web.total_bounds

cd14_bounds = [[float(south), float(west)], [float(north), float(east)]]

print(cd14_bounds)

# %% [markdown]
# ## Map style
# Best practices for a clean basemap:
# - **A quiet, light basemap** (Esri Light Gray Canvas): pale grey with no strong colors, so the data is the only thing that stands out
# - **Labels on top of the data.** The basemap comes in two parts, the land/water with no labels, and the labels by themselves. The data goes in between, so place names stay readable over the colored parcels
# - **Thin white lines between parcels** instead of black, so the map looks like a block pattern and not a mesh
# - **Standard colors:** NYC City Planning land use colors, so the maps read like official planning maps
# - **One small legend card**, a scale bar, and nothing else on screen

# %%
#the basemap tiles, Esri Light Gray Canvas, split into a no-labels layer and a labels-only layer
#these are free and don't need an API key
basemap_url    = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}"
labels_url     = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}"
basemap_credit = "Tiles &copy; Esri, HERE, Garmin, &copy; OpenStreetMap contributors"

# %%
#colors for the base layers
parcel_color   = "#d9d4cc"   #warm grey for parcels
parcel_edge    = "#ffffff"   #thin white lines between parcels
district_edge  = "#3a3a3a"   #dark grey district outline

#colors for the inundation zone
siz_color      = "#2f6f9f"   #deep flood blue
zone_fill      = "#9ec3dc"   #light blue for the zone itself

#colors for the change map
lost_all_color  = "#9e2a2b"   #dark red, lost all homes
lost_some_color = "#e09f7d"   #light red, lost some homes
gained_color    = "#2a9d8f"   #teal, gained homes
new_lot_color   = "#8d7db8"   #muted purple, new or renumbered lot

# %%
#NYC Department of City Planning standard land use colors
landuse_colors = {
    "One & Two Family":                 "#fdfda5",
    "Multi-Family Walk-Up":             "#fcb842",
    "Multi-Family Elevator":            "#b16e00",
    "Mixed Res & Commercial":           "#ff8341",
    "Commercial & Office":              "#fc2929",
    "Industrial & Manufacturing":       "#e362fb",
    "Transportation & Utility":         "#e0beeb",
    "Public Facilities & Institutions": "#44a3d5",
    "Open Space & Recreation":          "#78d271",
    "Parking Facilities":               "#bab8b6",
    "Vacant Land":                      "#555555",
    "Unknown":                          "#ffffff",
}

# %%
#a folder to save the finished maps in
os.makedirs("maps", exist_ok=True)

# %% [markdown]
# ## Map 1: Parcels in the Sandy inundation zone
# 2011 parcels (the year before Sandy). Parcels that touch the zone are blue, the rest are grey. The light blue underneath is the zone itself.

# %%
#style for each parcel: blue if it is in the zone, grey if not
def siz_style(feature):
    if feature["properties"]["siz"] == "yes":
        return {"fillColor": siz_color, "fillOpacity": 0.75, "color": parcel_edge, "weight": 0.3}
    else:
        return {"fillColor": parcel_color, "fillOpacity": 0.8, "color": parcel_edge, "weight": 0.3}

# %%
#style when you hover over a parcel: a dark outline
def hover_style(feature):
    return {"color": "#222222", "weight": 1.5}

# %%
#starting the map with no tiles, so we can add the basemap in two parts
m1 = folium.Map(tiles=None, control_scale=True, min_zoom=11, max_zoom=19)

#part 1 of the basemap: land and water, no labels
folium.TileLayer(basemap_url, attr=basemap_credit, max_native_zoom=16, max_zoom=19, control=False).add_to(m1)

#a layer that sits above the data, for the labels
folium.map.CustomPane("labels", z_index=650).add_to(m1)

# %%
#the zone, light blue, under the parcels
folium.GeoJson(
    zone_web,
    style_function=lambda feature: {"fillColor": zone_fill, "fillOpacity": 0.45, "weight": 0},
    interactive=False,
    control=False,
).add_to(m1)

# %%
#the 2011 parcels, with a hover box showing the address and homes
folium.GeoJson(
    p11_web,
    style_function=siz_style,
    highlight_function=hover_style,
    tooltip=folium.GeoJsonTooltip(
        fields=["Address", "landuse_name", "UnitsRes", "siz"],
        aliases=["Address", "Land use", "Homes", "In zone"],
    ),
    control=False,
).add_to(m1)

# %%
#the district outline, dashed, on top
folium.GeoJson(
    qn14_web,
    style_function=lambda feature: {"fill": False, "color": district_edge, "weight": 1.5, "dashArray": "5 4"},
    interactive=False,
    control=False,
).add_to(m1)

# %%
#part 2 of the basemap: just the labels, on top of everything
folium.TileLayer(labels_url, attr=basemap_credit, max_native_zoom=16, max_zoom=19, pane="labels", control=False).add_to(m1)

# %%
#the title and legend card, written in html
legend_1 = f"""
<div style="position: fixed; top: 80px; left: 12px; z-index: 9999;
            background: white; padding: 12px 16px; border-radius: 6px;
            box-shadow: 0 1px 4px rgba(0,0,0,0.25);
            font-family: system-ui, -apple-system, Segoe UI, sans-serif; font-size: 12px; line-height: 1.7;">
  <div style="font-size: 15px; font-weight: 600;">Sandy Inundation Zone</div>
  <div style="color: #666; margin-bottom: 6px;">Queens Community District 14, 2011 parcels</div>
  <div><span style="display:inline-block; width:12px; height:12px; background:{siz_color}; margin-right:6px;"></span>Parcel in the zone</div>
  <div><span style="display:inline-block; width:12px; height:12px; background:{parcel_color}; margin-right:6px;"></span>Parcel outside the zone</div>
  <div><span style="display:inline-block; width:12px; height:12px; background:{zone_fill}; margin-right:6px;"></span>Inundation zone</div>
  <div><span style="display:inline-block; width:12px; height:0; border-top:2px dashed {district_edge}; margin-right:6px; vertical-align:middle;"></span>CD14 boundary</div>
  <div style="color: #999; font-size: 10px; margin-top: 4px;">Source: NYC MapPLUTO 11v1, NYC Sandy Inundation Zone</div>
</div>
"""

m1.get_root().html.add_child(folium.Element(legend_1))

# %%
#zooming to CD14, saving, and showing the map
m1.fit_bounds(cd14_bounds)

m1.save("maps/map1_inundation_zone.html")

m1

# %% [markdown]
# ## Map 2: Land use, 2011 / 2013 / 2026
# Each year is its own layer. Use the buttons in the top right to switch between years and see what changed.

# %%
#style for each parcel: the color for its land use
def landuse_style(feature):
    landuse = feature["properties"]["landuse_name"]
    return {"fillColor": landuse_colors[landuse], "fillOpacity": 0.9, "color": parcel_edge, "weight": 0.3}

# %%
#starting the map and the basemap, same as map 1
m2 = folium.Map(tiles=None, control_scale=True, min_zoom=11, max_zoom=19)

folium.TileLayer(basemap_url, attr=basemap_credit, max_native_zoom=16, max_zoom=19, control=False).add_to(m2)

folium.map.CustomPane("labels", z_index=650).add_to(m2)

# %%
#the tooltip for the land use layers
landuse_fields  = ["Address", "landuse_name", "UnitsRes"]
landuse_aliases = ["Address", "Land use", "Homes"]

# %%
#2011 land use
#overlay=False makes the years radio buttons, so only one year shows at a time
folium.GeoJson(
    p11_web,
    name="2011 (before Sandy)",
    style_function=landuse_style,
    highlight_function=hover_style,
    tooltip=folium.GeoJsonTooltip(fields=landuse_fields, aliases=landuse_aliases),
    overlay=False,
    show=False,
).add_to(m2)

# %%
#2013 land use
folium.GeoJson(
    p13_web,
    name="2013 (after Sandy)",
    style_function=landuse_style,
    highlight_function=hover_style,
    tooltip=folium.GeoJsonTooltip(fields=landuse_fields, aliases=landuse_aliases),
    overlay=False,
    show=False,
).add_to(m2)

# %%
#2026 land use, this one shows first
folium.GeoJson(
    p26_web,
    name="2026 (today)",
    style_function=landuse_style,
    highlight_function=hover_style,
    tooltip=folium.GeoJsonTooltip(fields=landuse_fields, aliases=landuse_aliases),
    overlay=False,
    show=True,
).add_to(m2)

# %%
#the inundation zone as a blue outline, so you can see which land uses are inside it
folium.GeoJson(
    zone_web,
    name="Inundation zone outline",
    style_function=lambda feature: {"fill": False, "color": siz_color, "weight": 1, "opacity": 0.7},
    interactive=False,
).add_to(m2)

# %%
#the district outline
folium.GeoJson(
    qn14_web,
    style_function=lambda feature: {"fill": False, "color": district_edge, "weight": 1.5, "dashArray": "5 4"},
    interactive=False,
    control=False,
).add_to(m2)

#the labels on top
folium.TileLayer(labels_url, attr=basemap_credit, max_native_zoom=16, max_zoom=19, pane="labels", control=False).add_to(m2)

# %%
#the box in the top right for switching years, open so the choices are easy to see
folium.LayerControl(collapsed=False).add_to(m2)

# %%
#the title and legend card
legend_2 = f"""
<div style="position: fixed; top: 80px; left: 12px; z-index: 9999;
            background: white; padding: 12px 16px; border-radius: 6px;
            box-shadow: 0 1px 4px rgba(0,0,0,0.25);
            font-family: system-ui, -apple-system, Segoe UI, sans-serif; font-size: 12px; line-height: 1.6;">
  <div style="font-size: 15px; font-weight: 600;">Land Use</div>
  <div style="color: #666; margin-bottom: 6px;">Queens Community District 14</div>
  <div><span style="display:inline-block; width:12px; height:12px; background:{landuse_colors["One & Two Family"]}; border:1px solid #ccc; margin-right:6px;"></span>One & Two Family</div>
  <div><span style="display:inline-block; width:12px; height:12px; background:{landuse_colors["Multi-Family Walk-Up"]}; margin-right:6px;"></span>Multi-Family Walk-Up</div>
  <div><span style="display:inline-block; width:12px; height:12px; background:{landuse_colors["Multi-Family Elevator"]}; margin-right:6px;"></span>Multi-Family Elevator</div>
  <div><span style="display:inline-block; width:12px; height:12px; background:{landuse_colors["Mixed Res & Commercial"]}; margin-right:6px;"></span>Mixed Res & Commercial</div>
  <div><span style="display:inline-block; width:12px; height:12px; background:{landuse_colors["Commercial & Office"]}; margin-right:6px;"></span>Commercial & Office</div>
  <div><span style="display:inline-block; width:12px; height:12px; background:{landuse_colors["Industrial & Manufacturing"]}; margin-right:6px;"></span>Industrial & Manufacturing</div>
  <div><span style="display:inline-block; width:12px; height:12px; background:{landuse_colors["Transportation & Utility"]}; margin-right:6px;"></span>Transportation & Utility</div>
  <div><span style="display:inline-block; width:12px; height:12px; background:{landuse_colors["Public Facilities & Institutions"]}; margin-right:6px;"></span>Public Facilities & Institutions</div>
  <div><span style="display:inline-block; width:12px; height:12px; background:{landuse_colors["Open Space & Recreation"]}; margin-right:6px;"></span>Open Space & Recreation</div>
  <div><span style="display:inline-block; width:12px; height:12px; background:{landuse_colors["Parking Facilities"]}; margin-right:6px;"></span>Parking Facilities</div>
  <div><span style="display:inline-block; width:12px; height:12px; background:{landuse_colors["Vacant Land"]}; margin-right:6px;"></span>Vacant Land</div>
  <div><span style="display:inline-block; width:12px; height:0; border-top:2px solid {siz_color}; margin-right:6px; vertical-align:middle;"></span>Inundation zone</div>
  <div style="color: #999; font-size: 10px; margin-top: 4px;">Source: NYC MapPLUTO 11v1, 13v1, 26v1</div>
</div>
"""

m2.get_root().html.add_child(folium.Element(legend_2))

# %%
#zooming to CD14, saving, and showing the map
m2.fit_bounds(cd14_bounds)

m2.save("maps/map2_land_use.html")

m2

# %% [markdown]
# ## Map 3: Parcel change in homes since 2011
# Each later lot is matched to its 2011 lot by BBL, then sorted into a group:
# - **Lost all homes:** had homes in 2011, 0 now
# - **Lost some homes:** fewer homes than 2011, but not 0
# - **Gained homes:** more homes than 2011
# - **New or renumbered lot:** the BBL didn't exist in 2011 (lots that were split, merged or renumbered)
# - **No change:** same number of homes, shown in light grey so the changes stand out

# %%
#the 2011 homes for each lot, renamed so it doesn't clash with the later year's UnitsRes
units_11 = p11[["BBL", "UnitsRes"]].rename(columns={"UnitsRes": "units_2011"})

print(units_11.head())

# %%
#matching 2013 lots to their 2011 homes
#how="left" keeps every 2013 lot, lots with no 2011 match get NaN
change_13 = p13_web.merge(units_11, on="BBL", how="left")

#doing the same for 2026
change_26 = p26_web.merge(units_11, on="BBL", how="left")

# %%
#starting every lot as "No change", the groups below write over it
change_13["change"] = "No change"
change_26["change"] = "No change"

# %%
#2013 groups
change_13.loc[change_13["units_2011"].isna(), "change"] = "New or renumbered lot"
change_13.loc[change_13["UnitsRes"] > change_13["units_2011"], "change"] = "Gained homes"
change_13.loc[(change_13["UnitsRes"] < change_13["units_2011"]) & (change_13["UnitsRes"] > 0), "change"] = "Lost some homes"
change_13.loc[(change_13["units_2011"] > 0) & (change_13["UnitsRes"] == 0), "change"] = "Lost all homes"

print(change_13["change"].value_counts())

# %%
#2026 groups
change_26.loc[change_26["units_2011"].isna(), "change"] = "New or renumbered lot"
change_26.loc[change_26["UnitsRes"] > change_26["units_2011"], "change"] = "Gained homes"
change_26.loc[(change_26["UnitsRes"] < change_26["units_2011"]) & (change_26["UnitsRes"] > 0), "change"] = "Lost some homes"
change_26.loc[(change_26["units_2011"] > 0) & (change_26["UnitsRes"] == 0), "change"] = "Lost all homes"

print(change_26["change"].value_counts())

# %%
#the merge turned the 2011 homes into decimals (3.0), Int64 makes them whole numbers again and still allows blanks
change_13["units_2011"] = change_13["units_2011"].astype("Int64")
change_26["units_2011"] = change_26["units_2011"].astype("Int64")

# %%
#turning them into text so the blanks can say "-" in the hover box
change_13["units_2011"] = change_13["units_2011"].astype(str).replace("<NA>", "-")
change_26["units_2011"] = change_26["units_2011"].astype(str).replace("<NA>", "-")

# %%
#colors for each group
change_colors = {
    "Lost all homes":        lost_all_color,
    "Lost some homes":       lost_some_color,
    "Gained homes":          gained_color,
    "New or renumbered lot": new_lot_color,
    "No change":             parcel_color,
}

# %%
#style for each parcel: its group color, "No change" lots are faded so the changes stand out
def change_style(feature):
    group = feature["properties"]["change"]
    if group == "No change":
        return {"fillColor": change_colors[group], "fillOpacity": 0.5, "color": parcel_edge, "weight": 0.3}
    else:
        return {"fillColor": change_colors[group], "fillOpacity": 0.9, "color": parcel_edge, "weight": 0.3}

# %%
#starting the map and the basemap
m3 = folium.Map(tiles=None, control_scale=True, min_zoom=11, max_zoom=19)

folium.TileLayer(basemap_url, attr=basemap_credit, max_native_zoom=16, max_zoom=19, control=False).add_to(m3)

folium.map.CustomPane("labels", z_index=650).add_to(m3)

# %%
#the tooltip for the change layers
change_fields  = ["Address", "change", "units_2011", "UnitsRes", "siz"]
change_aliases = ["Address", "Change", "Homes in 2011", "Homes now", "In zone"]

# %%
#2011 to 2013, right after Sandy
folium.GeoJson(
    change_13,
    name="2011 to 2013 (right after Sandy)",
    style_function=change_style,
    highlight_function=hover_style,
    tooltip=folium.GeoJsonTooltip(fields=change_fields, aliases=change_aliases),
    overlay=False,
    show=False,
).add_to(m3)

# %%
#2011 to 2026, the long term change, this one shows first
folium.GeoJson(
    change_26,
    name="2011 to 2026 (long term)",
    style_function=change_style,
    highlight_function=hover_style,
    tooltip=folium.GeoJsonTooltip(fields=change_fields, aliases=change_aliases),
    overlay=False,
    show=True,
).add_to(m3)

# %%
#the inundation zone outline and the district outline
folium.GeoJson(
    zone_web,
    name="Inundation zone outline",
    style_function=lambda feature: {"fill": False, "color": siz_color, "weight": 1, "opacity": 0.7},
    interactive=False,
).add_to(m3)

folium.GeoJson(
    qn14_web,
    style_function=lambda feature: {"fill": False, "color": district_edge, "weight": 1.5, "dashArray": "5 4"},
    interactive=False,
    control=False,
).add_to(m3)

#the labels on top, and the box for switching layers
folium.TileLayer(labels_url, attr=basemap_credit, max_native_zoom=16, max_zoom=19, pane="labels", control=False).add_to(m3)

folium.LayerControl(collapsed=False).add_to(m3)

# %%
#the title and legend card
legend_3 = f"""
<div style="position: fixed; top: 80px; left: 12px; z-index: 9999;
            background: white; padding: 12px 16px; border-radius: 6px;
            box-shadow: 0 1px 4px rgba(0,0,0,0.25);
            font-family: system-ui, -apple-system, Segoe UI, sans-serif; font-size: 12px; line-height: 1.7;">
  <div style="font-size: 15px; font-weight: 600;">Change in Homes Since 2011</div>
  <div style="color: #666; margin-bottom: 6px;">Queens Community District 14, lots matched by BBL</div>
  <div><span style="display:inline-block; width:12px; height:12px; background:{lost_all_color}; margin-right:6px;"></span>Lost all homes</div>
  <div><span style="display:inline-block; width:12px; height:12px; background:{lost_some_color}; margin-right:6px;"></span>Lost some homes</div>
  <div><span style="display:inline-block; width:12px; height:12px; background:{gained_color}; margin-right:6px;"></span>Gained homes</div>
  <div><span style="display:inline-block; width:12px; height:12px; background:{new_lot_color}; margin-right:6px;"></span>New or renumbered lot</div>
  <div><span style="display:inline-block; width:12px; height:12px; background:{parcel_color}; margin-right:6px;"></span>No change</div>
  <div><span style="display:inline-block; width:12px; height:0; border-top:2px solid {siz_color}; margin-right:6px; vertical-align:middle;"></span>Inundation zone</div>
  <div style="color: #999; font-size: 10px; margin-top: 4px;">Source: NYC MapPLUTO 11v1, 13v1, 26v1</div>
</div>
"""

m3.get_root().html.add_child(folium.Element(legend_3))

# %%
#zooming to CD14, saving, and showing the map
m3.fit_bounds(cd14_bounds)

m3.save("maps/map3_parcel_change.html")

m3

# %% [markdown]
# ## Saving the map layers for GIS
# Every layer used in the web maps is saved as GeoJSON in `data/map_data/`. GeoJSON opens straight in QGIS or ArcGIS Pro (drag it in, or Add Data).
# 
# These are the web versions: latitude/longitude (EPSG:4326) and simplified shapes. For exact measurements in GIS, use the `_flagged.parquet` files, which are still in NY State Plane feet.

# %%
#a folder inside data for the GIS files
os.makedirs("data/map_data", exist_ok=True)

# %%
#the parcels for each year
p11_web.to_file("data/map_data/parcels_2011.geojson", driver="GeoJSON")
p13_web.to_file("data/map_data/parcels_2013.geojson", driver="GeoJSON")
p26_web.to_file("data/map_data/parcels_2026.geojson", driver="GeoJSON")

# %%
#the inundation zone and the district boundary
zone_web.to_file("data/map_data/inundation_zone_cd14.geojson", driver="GeoJSON")
qn14_web.to_file("data/map_data/cd14_boundary.geojson", driver="GeoJSON")

# %%
#the change layers had units_2011 turned into text for the hover box ("-" for blanks)
#GIS needs it as a number, so these copies turn it back ("-" becomes empty)
change_13_gis = change_13.copy()
change_26_gis = change_26.copy()

change_13_gis["units_2011"] = pd.to_numeric(change_13_gis["units_2011"], errors="coerce")
change_26_gis["units_2011"] = pd.to_numeric(change_26_gis["units_2011"], errors="coerce")

# %%
#saving the change layers
change_13_gis.to_file("data/map_data/change_2011_2013.geojson", driver="GeoJSON")
change_26_gis.to_file("data/map_data/change_2011_2026.geojson", driver="GeoJSON")

# %%
#checking everything saved
print(os.listdir("data/map_data"))

# %% [markdown]
# ## Layers for the final map (Exhibit 1)
# The final QGIS map shows the 2011 to 2026 parcel change

# %%
#floor area and number of buildings for each lot in 2011 and 2026, renamed so the years don't clash
bldg_11 = p11[["BBL", "BldgArea", "NumBldgs"]].rename(columns={"BldgArea": "area_2011", "NumBldgs": "bldgs_2011"})
bldg_26 = p26[["BBL", "BldgArea", "NumBldgs"]].rename(columns={"BldgArea": "area_2026", "NumBldgs": "bldgs_2026"})

print(bldg_11.head())

# %%
#starting from the GIS copy of the 2011-26 change layer (units_2011 is a number there)
#how="left" keeps every 2026 lot
final_26 = change_26_gis.merge(bldg_11, on="BBL", how="left")
final_26 = final_26.merge(bldg_26, on="BBL", how="left")

print(len(final_26), "lots, should be the same as change_26_gis:", len(change_26_gis))

# %%
#how much the floor area changed, as a share of the 2011 floor area (0.05 = 5%)
final_26["area_change"] = (final_26["area_2026"] - final_26["area_2011"]).abs() / final_26["area_2011"]

# %%
#record-only: units changed, but same number of buildings and floor area within 5% (the same rule as 02)
#units_2011 is empty for new or renumbered lots, so .notna() keeps them out
#lots with no floor area in 2011 get NaN for area_change, NaN <= 0.05 is False, so they never count as record-only
final_26["record_only"] = (
    (final_26["UnitsRes"] != final_26["units_2011"])
    & (final_26["units_2011"].notna())
    & (final_26["bldgs_2026"] == final_26["bldgs_2011"])
    & (final_26["area_change"] <= 0.05)
)

print("record-only lots:", final_26["record_only"].sum())

# %%
#how many lots in each change group are record-only
print(final_26[final_26["record_only"]]["change"].value_counts())

# %%
#the record-only lots with the biggest changes, Redfern Houses should be at the top
final_26["unit_change"] = final_26["UnitsRes"] - final_26["units_2011"]

print(final_26[final_26["record_only"]].sort_values("unit_change")[["Address", "units_2011", "UnitsRes", "unit_change"]].head(10))

#total units that only changed on paper
print("record-only units:", final_26[final_26["record_only"]]["unit_change"].sum())

# %%
#the map group starts as the change group from Map 3
final_26["map_group"] = final_26["change"]

#record-only lots get their own group, so they don't show up red or teal on the map
final_26.loc[final_26["record_only"], "map_group"] = "Record change only"

# %%
#splitting "No change" by the zone, so the base color shows where the zone is
final_26.loc[(final_26["map_group"] == "No change") & (final_26["siz"] == "yes"), "map_group"] = "No change, in zone"
final_26.loc[(final_26["map_group"] == "No change") & (final_26["siz"] == "no"), "map_group"] = "No change, outside zone"

# %%
#checking the final groups, these are the categories for the QGIS legend
print(final_26["map_group"].value_counts())

# %%
#dropping the helper columns, QGIS only needs the groups and the units
final_26 = final_26.drop(columns=["area_2011", "bldgs_2011", "area_2026", "bldgs_2026", "area_change"])

#saving it next to the other map layers
final_26.to_file("data/map_data/change_2011_2026_final.geojson", driver="GeoJSON")

# %% [markdown]
# ### Cleared lots that are still empty in 2026
# The lots cleared after the storm (from 02, Q2) that are **still vacant or parking** in 2026. On the map they get a black outline on top of the change colors, so Q2 shows up on the same map.

# %%
#the cleared lots from 02, with their 2026 status already worked out (status_2026)
cleared = gpd.read_file("data/map_data/lot_change.gpkg", layer="cleared_lots_2011")

print(len(cleared))
print(cleared["status_2026"].value_counts())

# %%
#keeping the lots that are still vacant or parking in 2026
#the Breezy Point co-op lots are left out, same as the Q2 table in 02 (one lot holds hundreds of houses)
still_empty = cleared[
    (cleared["status_2026"].isin(["Still vacant", "Parking"]))
    & (cleared["breezy"] == False)
].copy()

#should be 25 still vacant + 4 parking = 29, matching q2_cleared_lots_2026_status.csv
print(still_empty["status_2026"].value_counts())

# %%
#keeping only the columns the map needs
still_empty = still_empty[["BBL", "Address", "siz", "UnitsRes_2011", "status_2026", "OwnerType_2026", "geometry"]]

print(still_empty.head())

# %%
#converting to latitude/longitude so it lines up with the other GeoJSON layers, then saving
still_empty = still_empty.to_crs(4326)

still_empty.to_file("data/map_data/cleared_still_empty_2026.geojson", driver="GeoJSON")

# %% [markdown]
# ## Charts: housing and land use shifts

# %%
#matplotlib for the charts
import matplotlib.pyplot as plt

#ticker lets us put commas in big numbers on the axis (40,000 instead of 40000)
import matplotlib.ticker as mticker

# %%
#the look for every chart
plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
plt.rcParams["font.size"] = 10
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.titlelocation"] = "left"
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.spines.left"] = False
plt.rcParams["axes.edgecolor"] = "#bbbbbb"
plt.rcParams["axes.labelcolor"] = "#444444"
plt.rcParams["xtick.color"] = "#555555"
plt.rcParams["ytick.color"] = "#555555"
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 200
plt.rcParams["savefig.bbox"] = "tight"

# %%
#colors for the charts (checked for colorblind safety)
outside_color = "#f47230"   #orange, homes outside the zone
chart_gain    = "#2a9d8f"   #teal, gained (same as the change map)
chart_loss    = "#c0392b"   #red, lost

#one blue, light to dark, for the three years
color_2011 = "#84b9f3"
color_2013 = "#2370cd"
color_2026 = "#0e3d7e"

#text colors
text_dark  = "#222222"
text_light = "#666666"

# %%
#a folder for the charts
os.makedirs("charts", exist_ok=True)

# %% [markdown]
# ### Chart 1: Homes inside and outside the inundation zone
# Residential units from the summary table. "Outside the zone" is the total minus the units in the zone.

# %%
#homes in the zone for each year, from the summary table
units_siz_11 = summary.loc["residential units in siz", "2011"]
units_siz_13 = summary.loc["residential units in siz", "2013"]
units_siz_26 = summary.loc["residential units in siz", "2026"]

#homes outside the zone = total minus in the zone
units_out_11 = summary.loc["residential units (total)", "2011"] - units_siz_11
units_out_13 = summary.loc["residential units (total)", "2013"] - units_siz_13
units_out_26 = summary.loc["residential units (total)", "2026"] - units_siz_26

print(units_siz_11, units_siz_13, units_siz_26)
print(units_out_11, units_out_13, units_out_26)

# %%
#putting them in lists, one number per year
years      = ["2011", "2013", "2026"]
in_zone    = [units_siz_11, units_siz_13, units_siz_26]
out_zone   = [units_out_11, units_out_13, units_out_26]

#where each year sits on the x axis (0, 1, 2), and how wide each bar is
x = [0, 1, 2]
bar_width = 0.36

#the "outside" bars sit just to the right of the "in zone" bars (+ a small gap)
x_out = [0 + bar_width + 0.03, 1 + bar_width + 0.03, 2 + bar_width + 0.03]

# %%
fig, ax = plt.subplots(figsize=(8, 4.8))

#the two sets of bars
bars_in  = ax.bar(x, in_zone, width=bar_width, color=siz_color, label="In the inundation zone")
bars_out = ax.bar(x_out, out_zone, width=bar_width, color=outside_color, label="Outside the zone")

#the number on top of each bar, with commas
ax.bar_label(bars_in, fmt="{:,.0f}", padding=3, color=text_dark)
ax.bar_label(bars_out, fmt="{:,.0f}", padding=3, color=text_dark)

#year labels centered under each pair of bars
ax.set_xticks([0 + 0.195, 1 + 0.195, 2 + 0.195])
ax.set_xticklabels(["2011\nbefore Sandy", "2013\nafter Sandy", "2026\ntoday"])

#commas on the y axis, and light gridlines behind the bars
ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
ax.grid(axis="y", color="#e6e6e6")
ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0)

#pad leaves room under the title for the legend
ax.set_title("Most CD14 homes are in the Sandy inundation zone", pad=30)
ax.set_ylabel("Residential units")
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)

#source note under the chart
fig.text(0.01, -0.04, "Source: NYC MapPLUTO 11v1, 13v1, 26v1. Units on lots touching the Sandy Inundation Zone.", color=text_light, fontsize=8)

plt.savefig("charts/chart1_homes_in_zone.png")
plt.show()

# %% [markdown]
# ### Chart 2: Homes by building type in the zone
# How the mix of housing in the zone shifted. Residential units are added up by land use, for the four land uses that hold homes.

# %%
#adding up homes by land use, only lots in the zone
#groupby puts lots with the same land use together, then sum adds up their units
units_type_11 = p11[p11["siz"] == "yes"].groupby("landuse_name")["UnitsRes"].sum()
units_type_13 = p13[p13["siz"] == "yes"].groupby("landuse_name")["UnitsRes"].sum()
units_type_26 = p26[p26["siz"] == "yes"].groupby("landuse_name")["UnitsRes"].sum()

print(units_type_11)

# %%
#putting the three years side by side
units_type = pd.DataFrame({
    "2011": units_type_11,
    "2013": units_type_13,
    "2026": units_type_26,
})

#keeping only the four housing land uses, in order from smallest buildings to largest
housing_types = ["One & Two Family", "Multi-Family Walk-Up", "Multi-Family Elevator", "Mixed Res & Commercial"]

units_type = units_type.loc[housing_types]

units_type

# %%
#the change from 2011 to 2026 for each type
units_type["change 2011-26"] = units_type["2026"] - units_type["2011"]

units_type

# %%
#where each building type sits on the y axis, and how thick each bar is
y = [0, 1, 2, 3]
bar_height = 0.25

#the three years stack downward inside each group
y_11 = [0 - bar_height, 1 - bar_height, 2 - bar_height, 3 - bar_height]
y_13 = [0, 1, 2, 3]
y_26 = [0 + bar_height, 1 + bar_height, 2 + bar_height, 3 + bar_height]

# %%
fig, ax = plt.subplots(figsize=(8, 5.2))

#one set of bars per year, a little shorter than the gap so there's space between them
bars_11 = ax.barh(y_11, units_type["2011"], height=bar_height - 0.03, color=color_2011, label="2011")
bars_13 = ax.barh(y_13, units_type["2013"], height=bar_height - 0.03, color=color_2013, label="2013")
bars_26 = ax.barh(y_26, units_type["2026"], height=bar_height - 0.03, color=color_2026, label="2026")

#the number at the end of each bar
ax.bar_label(bars_11, fmt="{:,.0f}", padding=3, color=text_light, fontsize=8)
ax.bar_label(bars_13, fmt="{:,.0f}", padding=3, color=text_light, fontsize=8)
ax.bar_label(bars_26, fmt="{:,.0f}", padding=3, color=text_dark, fontsize=8)

#building types down the side, first one on top
ax.set_yticks(y)
ax.set_yticklabels(housing_types)
ax.invert_yaxis()
ax.tick_params(axis="y", length=0)

#commas on the x axis, light gridlines, extra room on the right for the labels
ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
ax.grid(axis="x", color="#e6e6e6")
ax.set_axisbelow(True)
biggest = units_type[["2011", "2013", "2026"]].max().max()
ax.set_xlim(0, biggest * 1.12)

ax.set_title("Homes in the inundation zone by building type", pad=30)
ax.set_xlabel("Residential units")
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)

fig.text(0.01, -0.03, "Source: NYC MapPLUTO 11v1, 13v1, 26v1. Units on lots touching the Sandy Inundation Zone.", color=text_light, fontsize=8)

plt.savefig("charts/chart2_homes_by_type.png")
plt.show()

# %% [markdown]
# ### Chart 3: Lots that lost or gained homes in the zone
# The same groups as Map 3, counted for lots in the zone only. This compares right after Sandy (2013) with today (2026).

# %%
#lots in the zone only
change_13_siz = change_13[change_13["siz"] == "yes"]
change_26_siz = change_26[change_26["siz"] == "yes"]

#counting each group
groups_13 = change_13_siz["change"].value_counts()
groups_26 = change_26_siz["change"].value_counts()

print(groups_13)
print(groups_26)

# %%
#side by side, keeping the four change groups (not "No change", it would dwarf the others)
change_groups = ["Lost all homes", "Lost some homes", "Gained homes", "New or renumbered lot"]

groups = pd.DataFrame({
    "2011-13": groups_13,
    "2011-26": groups_26,
})

groups = groups.loc[change_groups]

groups

# %%
#where each group sits, and the two bars inside each group
y = [0, 1, 2, 3]
bar_height = 0.36

y_13 = [0 - bar_height / 2, 1 - bar_height / 2, 2 - bar_height / 2, 3 - bar_height / 2]
y_26 = [0 + bar_height / 2, 1 + bar_height / 2, 2 + bar_height / 2, 3 + bar_height / 2]

# %%
fig, ax = plt.subplots(figsize=(8, 4.4))

bars_13 = ax.barh(y_13, groups["2011-13"], height=bar_height - 0.04, color=color_2011, label="2011 to 2013 (right after Sandy)")
bars_26 = ax.barh(y_26, groups["2011-26"], height=bar_height - 0.04, color=color_2026, label="2011 to 2026 (today)")

ax.bar_label(bars_13, fmt="{:,.0f}", padding=3, color=text_light)
ax.bar_label(bars_26, fmt="{:,.0f}", padding=3, color=text_dark)

ax.set_yticks(y)
ax.set_yticklabels(change_groups)
ax.invert_yaxis()
ax.tick_params(axis="y", length=0)

ax.grid(axis="x", color="#e6e6e6")
ax.set_axisbelow(True)
ax.set_xlim(0, groups["2011-26"].max() * 1.15)

ax.set_title("Lots in the zone that changed since 2011", pad=30)
ax.set_xlabel("Number of lots")
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)

fig.text(0.01, -0.03, "Lots matched to 2011 by BBL. New or renumbered lots had no 2011 match (splits, merges, renumbering).", color=text_light, fontsize=8)

plt.savefig("charts/chart3_lots_changed.png")
plt.show()

# %% [markdown]
# ### Chart 4: Land use change in the zone, 2011 to 2026
# The change in number of lots for each land use, from the `landuse_siz` table. Gains go right in teal, losses go left in red.

# %%
#the change column, sorted from biggest gain to biggest loss
landuse_change = landuse_siz["change 2011-26"].sort_values(ascending=False)

landuse_change

# %%
#splitting into gains and losses, so each can get its own color
landuse_gains  = landuse_change[landuse_change > 0]
landuse_losses = landuse_change[landuse_change <= 0]

print(landuse_gains)
print(landuse_losses)

# %%
fig, ax = plt.subplots(figsize=(8, 5.6))

#gains and losses as separate bar sets, with the land use names as the y labels
bars_gain = ax.barh(landuse_gains.index, landuse_gains, height=0.7, color=chart_gain, label="More lots")
bars_loss = ax.barh(landuse_losses.index, landuse_losses, height=0.7, color=chart_loss, label="Fewer lots")

#the number at the end of each bar, + sign on gains
ax.bar_label(bars_gain, fmt="+{:,.0f}", padding=3, color=text_dark)
ax.bar_label(bars_loss, fmt="{:,.0f}", padding=3, color=text_dark)

#a line at zero so it is clear which way each bar goes
ax.axvline(0, color="#888888", linewidth=0.8)

#biggest gain on top, room on both sides for the labels
ax.invert_yaxis()
ax.tick_params(axis="y", length=0)
ax.set_xlim(landuse_change.min() * 1.8, landuse_change.max() * 1.2)
ax.grid(axis="x", color="#e6e6e6")
ax.set_axisbelow(True)
ax.spines["bottom"].set_visible(False)

ax.set_title("Land use change in the inundation zone, 2011 to 2026")
ax.set_xlabel("Change in number of lots")
ax.legend(frameon=False, loc="lower right")

fig.text(0.01, -0.03, "Source: NYC MapPLUTO 11v1, 26v1. Lots touching the Sandy Inundation Zone. Unknown = no land use code.", color=text_light, fontsize=8)

plt.savefig("charts/chart4_land_use_change.png")
plt.show()


