import os

import numpy as np
import pandas as pd
from cartopy.io import shapereader
from plotnine import (
    aes,
    coord_equal,
    element_blank,
    element_rect,
    element_text,
    geom_path,
    geom_point,
    geom_polygon,
    geom_text,
    ggplot,
    labs,
    theme,
    theme_void,
)
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REVISION_DIR = os.path.join(SCRIPT_DIR, "..", "Revision1")
MAP_OUTPUT = os.path.join(REVISION_DIR, "station_map.pdf")

MM_TO_IN = 0.03937
MAP_WIDTH_MM = 90
MAP_HEIGHT_MM = 60

# Wong/Okabe-Ito orange, used for colorblind-safe station markers.
STATION_COLOR = "#E69F00"
FONT_FAMILY = "Times New Roman"
FONT_SIZE = 8
CONUS_POSTAL = {
    "AL", "AR", "AZ", "CA", "CO", "CT", "DC", "DE", "FL", "GA",
    "IA", "ID", "IL", "IN", "KS", "KY", "LA", "MA", "MD", "ME",
    "MI", "MN", "MO", "MS", "MT", "NC", "ND", "NE", "NH", "NJ",
    "NM", "NV", "NY", "OH", "OK", "OR", "PA", "RI", "SC", "SD",
    "TN", "TX", "UT", "VA", "VT", "WA", "WI", "WV", "WY",
}


def conus_albers(lon, lat):
    """Project lon/lat to CONUS Albers Equal Area coordinates."""
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)

    lat_1 = np.deg2rad(29.5)
    lat_2 = np.deg2rad(45.5)
    lat_0 = np.deg2rad(23.0)
    lon_0 = np.deg2rad(-96.0)

    phi = np.deg2rad(lat)
    lam = np.deg2rad(lon)
    n = 0.5 * (np.sin(lat_1) + np.sin(lat_2))
    c = np.cos(lat_1) ** 2 + 2 * n * np.sin(lat_1)
    rho = np.sqrt(c - 2 * n * np.sin(phi)) / n
    rho_0 = np.sqrt(c - 2 * n * np.sin(lat_0)) / n
    theta = n * (lam - lon_0)

    x = rho * np.sin(theta)
    y = rho_0 - rho * np.cos(theta)
    return x, y


def station_table():
    """Hardcoded values from the reviewer-facing station metadata table."""
    stations = [
        ("BON", 40.05, -88.37, 230, 9.1),
        ("DRA", 36.62, -116.02, 1007, 3.8),
        ("FPK", 48.31, -105.10, 634, 5.9),
        ("GWN", 34.25, -89.87, 98, 6.7),
        ("PSU", 40.72, -77.93, 376, 4.3),
        ("SXF", 43.73, -96.62, 473, 5.9),
        ("TBL", 40.12, -105.24, 1689, 4.8),
    ]
    df = pd.DataFrame(stations, columns=["station", "lat", "lon", "elev", "missing"])
    df["x"], df["y"] = conus_albers(df["lon"], df["lat"])
    df["label_x"] = df["x"]
    df["label_y"] = df["y"] - 0.01
    df.loc[df["station"] == "DRA", "label_x"] -= 0.02
    df.loc[df["station"] == "PSU", "label_x"] += 0.04
    df.loc[df["station"] == "BON", "label_x"] += 0.04
    df["label"] = df.apply(
        lambda row: (
            f"{row['station']}\n"
            f"{row['lat']:.2f}°N\n"
            f"{abs(row['lon']):.2f}°W\n"
            f"{int(row['elev'])} m\n"
            f"{row['missing']:.1f}%"
        ),
        axis=1,
    )
    return df


def polygon_rows(geometry, group_prefix):
    """Convert a Shapely polygon geometry into plotnine polygon rows."""
    rows = []
    polygons = geometry.geoms if isinstance(geometry, MultiPolygon) else [geometry]
    for poly_idx, polygon in enumerate(polygons):
        if not isinstance(polygon, Polygon):
            continue
        lon, lat = polygon.exterior.xy
        x, y = conus_albers(lon, lat)
        rows.extend(
            {"x": px, "y": py, "group": f"{group_prefix}_{poly_idx}"}
            for px, py in zip(x, y)
        )
    return rows


def line_rows(geometry, group_prefix):
    """Convert a Shapely line geometry into plotnine path rows."""
    rows = []
    lines = geometry.geoms if isinstance(geometry, MultiLineString) else [geometry]
    for line_idx, line in enumerate(lines):
        if not isinstance(line, LineString):
            continue
        lon, lat = line.xy
        x, y = conus_albers(lon, lat)
        rows.extend(
            {"x": px, "y": py, "group": f"{group_prefix}_{line_idx}"}
            for px, py in zip(x, y)
        )
    return rows


def conus_boundary_data():
    """Load lower-48 state polygons and state boundaries from Natural Earth."""
    shp_path = shapereader.natural_earth(
        resolution="50m",
        category="cultural",
        name="admin_1_states_provinces_lakes",
    )
    records = shapereader.Reader(shp_path).records()

    polygon_data = []
    line_data = []
    for idx, record in enumerate(records):
        attrs = record.attributes
        if attrs.get("adm0_a3") != "USA" or attrs.get("postal") not in CONUS_POSTAL:
            continue
        geometry = record.geometry
        polygon_data.extend(polygon_rows(geometry, f"state_{idx}"))
        line_data.extend(line_rows(geometry.boundary, f"border_{idx}"))

    return pd.DataFrame(polygon_data), pd.DataFrame(line_data)


def graticule_data():
    """Build projected latitude/longitude grid lines and labels."""
    rows = []
    label_rows = []
    lon_ticks = [-120, -110, -100, -90, -80, -70]
    lat_ticks = [25, 30, 35, 40, 45, 50]

    lat_values = np.linspace(24, 50.5, 180)
    for lon in lon_ticks:
        x, y = conus_albers(np.full_like(lat_values, lon), lat_values)
        rows.extend(
            {"x": px, "y": py, "group": f"lon_{lon}"}
            for px, py in zip(x, y)
        )
        if lon not in {-120, -70}:
            lx, ly = conus_albers([lon], [24.8])
            label_rows.append({"x": lx[0], "y": ly[0], "label": f"{abs(lon)}°W", "ha": "center", "va": "top"})

    lon_values = np.linspace(-125, -66, 240)
    for lat in lat_ticks:
        x, y = conus_albers(lon_values, np.full_like(lon_values, lat))
        rows.extend(
            {"x": px, "y": py, "group": f"lat_{lat}"}
            for px, py in zip(x, y)
        )
        if lat not in {30, 35}:
            lx, ly = conus_albers([-122.5], [lat])
            label_rows.append({"x": lx[0], "y": ly[0], "label": f"{lat}°N", "ha": "right", "va": "center"})

    return pd.DataFrame(rows), pd.DataFrame(label_rows)


def map_bounds(states):
    """Use the projected state polygons so the full CONUS is kept in frame."""
    xmin = states["x"].min()
    xmax = states["x"].max()
    ymin = states["y"].min()
    ymax = states["y"].max()
    xpad = (xmax - xmin) * 0.06
    ypad = (ymax - ymin) * 0.10
    return xmin - xpad, xmax + xpad, ymin - ypad, ymax + ypad


def plot_station_map():
    os.makedirs(REVISION_DIR, exist_ok=True)

    stations = station_table()
    states, borders = conus_boundary_data()
    graticules, graticule_labels = graticule_data()
    xmin, xmax, ymin, ymax = map_bounds(states)

    plot = (
        ggplot()
        + geom_path(
            graticules,
            aes("x", "y", group="group"),
            color="#cccccc",
            linetype="dashed",
            size=0.2,
        )
        + geom_polygon(
            states,
            aes("x", "y", group="group"),
            fill="#f7f7f7",
            color=None,
        )
        + geom_path(
            borders,
            aes("x", "y", group="group"),
            color="#bdbdbd",
            size=0.25,
        )
        + geom_point(
            stations,
            aes("x", "y"),
            color=STATION_COLOR,
            fill=STATION_COLOR,
            size=2.6,
            stroke=0.25,
        )
        + geom_text(
            stations,
            aes("label_x", "label_y", label="label"),
            size=FONT_SIZE,
            family=FONT_FAMILY,
            va="top",
            lineheight=0.9,
        )
        + geom_text(
            graticule_labels,
            aes("x", "y", label="label", ha="ha", va="va"),
            size=FONT_SIZE,
            family=FONT_FAMILY,
        )
        + coord_equal(xlim=(xmin, xmax), ylim=(ymin, ymax), expand=False)
        + labs(x=None, y=None)
        + theme_void()
        + theme(
            figure_size=(MAP_WIDTH_MM * MM_TO_IN, MAP_HEIGHT_MM * MM_TO_IN),
            dpi=300,
            text=element_text(family=FONT_FAMILY, size=FONT_SIZE),
            axis_text=element_blank(),
            axis_ticks=element_blank(),
            axis_title=element_blank(),
            panel_grid=element_blank(),
            axis_line=element_blank(),
            panel_background=element_rect(fill="white", color="white"),
            panel_border=element_blank(),
            plot_background=element_rect(fill="white", color="white"),
            plot_margin=0.01,
        )
    )
    plot.save(MAP_OUTPUT, width=MAP_WIDTH_MM * MM_TO_IN, height=MAP_HEIGHT_MM * MM_TO_IN, dpi=300)
    print(f"Station map saved to {MAP_OUTPUT}")


if __name__ == "__main__":
    plot_station_map()
