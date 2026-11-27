#01 Data Ingestion

# %%
import geopandas as gpd
import matplotlib.pyplot as plt
import sys
import certifi
import pyproj

# %%
#sandy inudation zone
url = "https://data.cityofnewyork.us/resource/5xsi-dfpx.geojson"
siz = gpd.read_file(url)

print(siz.head())
print(siz.crs)

# %%
#PLUTO 2011
p11 = gpd.read_file(
    "zip://data/mappluto_11v1.zip/MapPLUTO_11v1/Queens/QNMapPLUTO.shp",
    where = "CD = 414"
)

print(p11.head())
print(p11.crs)

#PLUTO 2013
p13 = gpd.read_file(
    "zip://data/mappluto_13v1.zip/MapPLUTO_13v1/Queens/QNMapPLUTO.shp",
    where = "CD = 414"
)

print(p13.head())
print(p13.crs)

#PLUTO 2026
p26 = gpd.read_file(
    "zip://data/nyc_mappluto_26v1_arc_shp.zip/MapPLUTO.shp",
    where = "CD = 414"
)

print(p26.head())
print(p26.crs)

# %%
#converting siz to EPSG:2263 since thats what the PLUTO data is
siz = siz.to_crs("EPSG:2263")

# %%
#getting the CDTA boundaries
url_cd = "https://data.cityofnewyork.us/resource/xn3r-zk6y.geojson"
cdta = gpd.read_file(url_cd)
cdta = cdta.to_crs("EPSG:2263")

# %%
#grabbing qn14
qn14 = cdta[cdta["cdta2020"] == "QN14"]

# %%
#clip siz to qn14 size
siz14 = gpd.clip(siz,qn14)

# %%
# Interactive map with the Sandy Inundation Zone
m = siz14.explore(
    name="Sandy Inundation Zone",
    color="royalblue",
    fill_opacity=0.3,
    tooltip=True,  
)

# Overlay boundary layers
p26.explore(
    m=m,
    name="P26",
    color="slateblue",
    style_kwds={"fill": False, "weight": 1.5, "opacity": 0.7},
    tooltip=False,
)

p11.explore(
    m=m,
    name="P11",
    color="teal",
    style_kwds={"fill": False, "weight": 2.0, "opacity": 0.85},
    tooltip=False,
)

p13.explore(
    m=m,
    name="P13",
    color="darkorange",
    style_kwds={"fill": False, "weight": 2.5, "opacity": 1.0},
    tooltip=True,
)

# Add a layer toggle control in the top-right corner
import folium
folium.LayerControl().add_to(m)

# Display 
m

m.save("data/qn14_map.html")

# %%
#saving layers as GeoParquet so later notebooks can load them without re-running this
from pathlib import Path

out_dir = Path("data/processed")
out_dir.mkdir(parents=True, exist_ok=True)

layers = {"p11": p11, "p13": p13, "p26": p26, "siz": siz,
          "siz14": siz14, "cdta": cdta, "qn14": qn14}

for name, gdf in layers.items():
    gdf.to_parquet(out_dir / f"{name}.parquet")
    print(f"saved {name}: {len(gdf)} rows -> {out_dir / f'{name}.parquet'}")


