"""
Neighbourhood features from Bahrain Open Data (places) and WorldPop (population).
Written for 13_neighbourhood_features.
"""
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics.pairwise import haversine_distances

from notebooks.scripts.data import DATA_DIR

GEO_CACHE = DATA_DIR / "geo_cache"

PORTAL_URL = "https://www.data.gov.bh/api/explore/v2.1/catalog/datasets/{}/exports/csv"
WORLDPOP_URL = (
    "https://data.worldpop.org/GIS/Population/Global_2015_2030/R2025A/{year}/"
    "BHR/v1/100m/constrained/bhr_pop_{year}_CN_100m_R2025A_v1.tif"
)

EARTH_RADIUS_KM = 6371.0088

# short name: dataset name on data.gov.bh
portal_datasets = {
    "banks": "banking-and-financial-services",
    "cemeteries": "cemeteries",
    "embassies": "embassies",
    "cinemas": "geographical-locations-of-cinemas",
    "clinics": "geographical-locations-of-clinics",
    "entertainment": "geographical-locations-of-entertainment-areas",
    "gardens": "geographical-locations-of-gardens",
    "government": "geographical-locations-of-government-offices",
    "handicrafts": "geographical-locations-of-handicraft-centers",
    "health": "geographical-locations-of-health-medical-centers",
    "historical": "geographical-locations-of-historical-sites",
    "hospitals": "geographical-locations-of-hospitals",
    "hotels": "geographical-locations-of-hotels-apartments",
    "landmarks": "geographical-locations-of-landmarks",
    "museums": "geographical-locations-of-museums",
    "shops": "geographical-locations-of-other-shops",
    "sports": "geographical-locations-of-other-sports-facilities",
    "private_schools": "geographical-locations-of-private-schools",
    "public_schools": "geographical-locations-of-public-schools",
    "resorts": "geographical-locations-of-resorts",
    "dining": "geographical-locations-of-restaurants-cafes",
    "malls": "geographical-locations-of-shopping-malls",
    "social_centers": "geographical-locations-of-social-centers",
    "social_services": "geographical-locations-of-social-services",
    "clubs": "geographical-locations-of-sports-facilities",
    "groceries": "geographical-locations-of-supermarket-hypermarkets",
    "souqs": "geographical-locations-of-traditional-markets-souqs",
    "training": "geographical-locations-of-training-institutes-and-centers",
    "universities": "geographical-locations-of-universities-and-training-institutes",
    "youth": "geographical-locations-of-youth-centers",
    "petrol": "petrol-stations",
    "police": "police-and-fire-department",
    "religious": "religious-places",
    "seaports": "seaports",
    "telecom": "telecommunications-services",
    "travel": "travel-and-cargo-services",
}


def download(url, path):
    """
    Downloads url to path once; later calls reuse the saved file.
    """
    if not path.exists():
        GEO_CACHE.mkdir(exist_ok=True)
        urlretrieve(url, path)

    return path


def load_portal(datasets=portal_datasets) -> dict[str, pd.DataFrame]:
    """
    Loads every portal table (downloads the ones not cached yet), keeping rows inside Bahrain.
    """
    tables = {}

    for name, dataset in datasets.items():
        path = download(PORTAL_URL.format(dataset), GEO_CACHE / f"{name}.csv")
        table = pd.read_csv(path, sep=";", encoding="utf-8-sig")

        in_bahrain = table.y_latitude.between(25.5, 26.4) & table.x_longitude.between(50.3, 50.9)
        tables[name] = table[in_bahrain]

    return tables


def distance_km(places, points) -> np.ndarray:
    """
    Great-circle distance in km from every place (rows) to every point (columns).
    Both take latitude, longitude pairs.
    """
    return haversine_distances(np.radians(places), np.radians(points)) * EARTH_RADIUS_KM


def poi_distances(places, table, subtype=".*") -> np.ndarray:
    """
    Distance from every place to every portal record whose subtype matches the pattern.
    The same name at the same spot is counted once.
    """
    points = (
        table[table.subtype.str.fullmatch(subtype, na=False)]
        .drop_duplicates(["name", "y_latitude", "x_longitude"])
    )

    return distance_km(places, points[["y_latitude", "x_longitude"]])


def count_within(places, table, subtype=".*", radius=1.5) -> np.ndarray:
    """
    Number of matching portal records within radius km of every place.
    """
    return (poi_distances(places, table, subtype) <= radius).sum(axis=1)


def population_within(places, year, radii=(0.5, 1.5, 3)) -> pd.DataFrame:
    """
    People living within each radius (km) of every place, from the WorldPop ~100 m grid.
    One column per radius.
    """
    path = download(WORLDPOP_URL.format(year=year), GEO_CACHE / f"{year}.tif")

    with Image.open(path) as image:
        cell_lon, cell_lat, _ = image.tag_v2[33550]  # size of one grid cell
        top_lon, top_lat = image.tag_v2[33922][3:5]  # top-left corner
        grid = np.asarray(image, dtype=float)

    # centre of every populated cell
    row, col = np.where(grid > 0)
    cells = np.column_stack([top_lat - (row + 0.5) * cell_lat, top_lon + (col + 0.5) * cell_lon])
    people = grid[row, col]

    km = distance_km(places, cells)

    return pd.DataFrame(
        {radius: (km <= radius) @ people for radius in radii},
        index=places.index
    )
