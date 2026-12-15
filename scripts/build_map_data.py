"""
Generates the maps that come with the package (src/grapharium/map/data/*.json) from Natural Earth
(public domain, https://www.naturalearthdata.com).

    python scripts/build_map_data.py [folder_with_the_geojson_files]

Without a folder, it downloads the GeoJSON files from the nvkelso/natural-earth-vector repository.

- world.json: countries of ne_110m_admin_0_countries plus those of ne_50m that are not in the 110m
  scale (microstates and islands: Singapore, Malta, Bahrain...). Antarctica is not a region (it has
  no data to join and in flat maps it would take up a huge strip): it goes separately, in
  "background", as background land for the maps that show the whole sphere (the globe of
  bubble_map_chart).
- us_states.json: the 50 states and DC of ne_110m_admin_1_states_provinces.

Each country or state keeps only what choropleth_chart uses: an id (ISO 3166-1 alpha-3 or the
postal abbreviation), the name, the continent (countries only), the point where its label goes, the
approximate area (to label the largest regions), the aliases it is recognized by (names in English
and Spanish, World Bank and Gapminder variants, ISO and numeric codes) and the geometry with the
coordinates rounded to 2 decimals (~1 km, more than enough at this scale).
"""

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from grapharium.map._geo import area_km2, clean_geometry, normalize_key  # noqa: E402

OUT = ROOT / "src" / "grapharium" / "map" / "data"
SOURCE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
DECIMALS = 2

# Usual variants of the names (World Bank, Gapminder, UN, common use) that are not in the
# properties of Natural Earth. Key: the id of the country.
COUNTRY_ALIASES = {
    "USA": ["USA", "US", "U.S.", "United States", "America"],
    "GBR": ["UK", "United Kingdom", "Great Britain", "Britain"],
    "RUS": ["Russia", "Russian Federation"],
    "KOR": ["South Korea", "Korea, Rep.", "Republic of Korea", "Korea"],
    "PRK": ["North Korea", "Korea, Dem. Rep.", "Korea, Dem. People's Rep.", "DPRK"],
    "COD": ["Congo, Dem. Rep.", "DR Congo", "DRC", "Democratic Republic of the Congo",
            "Congo (Kinshasa)"],
    "COG": ["Congo, Rep.", "Republic of the Congo", "Congo (Brazzaville)", "Congo"],
    "CIV": ["Ivory Coast", "Cote d'Ivoire"],
    "CZE": ["Czech Republic", "Czechia"],
    "MKD": ["Macedonia", "North Macedonia", "Macedonia, FYR"],
    "SWZ": ["Swaziland", "Eswatini"],
    "MMR": ["Burma", "Myanmar"],
    "LAO": ["Lao", "Laos", "Lao PDR"],
    "VNM": ["Vietnam", "Viet Nam"],
    "IRN": ["Iran", "Iran, Islamic Rep."],
    "SYR": ["Syria", "Syrian Arab Republic"],
    "EGY": ["Egypt, Arab Rep."],
    "YEM": ["Yemen, Rep."],
    "VEN": ["Venezuela, RB"],
    "GMB": ["Gambia, The", "The Gambia"],
    "BHS": ["Bahamas, The", "The Bahamas"],
    "KGZ": ["Kyrgyz Republic"],
    "SVK": ["Slovak Republic"],
    "TUR": ["Turkey", "Turkiye"],
    "TLS": ["East Timor", "Timor-Leste"],
    "BRN": ["Brunei Darussalam"],
    "CPV": ["Cape Verde", "Cabo Verde"],
    "FSM": ["Micronesia", "Micronesia, Fed. Sts."],
    "LCA": ["St. Lucia"],
    "VCT": ["St. Vincent and the Grenadines"],
    "KNA": ["St. Kitts and Nevis"],
    "STP": ["Sao Tome and Principe"],
    "HKG": ["Hong Kong SAR, China"],
    "MAC": ["Macao SAR, China", "Macau"],
    "PSE": ["Palestine", "West Bank and Gaza"],
    "BIH": ["Bosnia"],
    "ARE": ["UAE"],
    "VAT": ["Vatican City", "Holy See"],
    "NLD": ["Holland", "The Netherlands"],
}
COUNTRY_NAME_FIELDS = ("NAME", "NAME_LONG", "ADMIN", "GEOUNIT", "SUBUNIT", "BRK_NAME",
                       "NAME_SORT", "NAME_ALT", "FORMAL_EN", "NAME_EN", "NAME_ES")
COUNTRY_CODE_FIELDS = ("ISO_A3", "ISO_A3_EH", "ADM0_A3", "WB_A3", "ISO_A2", "ISO_A2_EH",
                       "ISO_N3", "ISO_N3_EH")
STATE_FIELDS = ("name", "postal", "iso_3166_2", "code_hasc", "gn_name", "woe_name",
                "name_es", "name_en")


def _load(folder: Path | None, name: str) -> list[dict]:
    if folder is not None:
        text = (folder / f"{name}.geojson").read_text(encoding="utf-8")
    else:
        with urllib.request.urlopen(SOURCE + f"{name}.geojson") as response:
            text = response.read().decode("utf-8")
    return json.loads(text)["features"]


def _valid(value) -> bool:
    return value not in (None, "", "-99", -99, "-099")


def _aliases(values, primary: str) -> list[str]:
    """Unique aliases (by their normalized form), the main name first."""
    seen, out = set(), []
    for value in [primary, *values]:
        if not _valid(value):
            continue
        value = str(value)
        key = normalize_key(value)
        if key and key not in seen:
            seen.add(key)
            out.append(value)
    return out


def _drop_ambiguous(features: list[dict]) -> None:
    """Removes the aliases that point to two regions (except the main name)."""
    owners: dict[str, set[str]] = {}
    for f in features:
        for alias in f["aliases"]:
            owners.setdefault(normalize_key(alias), set()).add(f["id"])
    for f in features:
        f["aliases"] = [a for i, a in enumerate(f["aliases"])
                        if i == 0 or len(owners[normalize_key(a)]) == 1]


def build_world(folder: Path | None) -> dict:
    low = _load(folder, "ne_110m_admin_0_countries")
    mid = _load(folder, "ne_50m_admin_0_countries")
    have = {f["properties"]["ADM0_A3"] for f in low}
    features, background = [], []
    for f in low + [f for f in mid if f["properties"]["ADM0_A3"] not in have]:
        p = f["properties"]
        if p["CONTINENT"] == "Antarctica":
            background.append(clean_geometry(f["geometry"], DECIMALS))
            continue
        fid = next(p[k] for k in ("ISO_A3", "ISO_A3_EH", "ADM0_A3") if _valid(p[k]))
        names = [p.get(k) for k in COUNTRY_NAME_FIELDS] + COUNTRY_ALIASES.get(fid, [])
        codes = [p.get(k) for k in COUNTRY_CODE_FIELDS]
        geometry = clean_geometry(f["geometry"], DECIMALS)
        features.append({
            "id": fid,
            "name": p["NAME"],
            "continent": p["CONTINENT"],
            "label": [round(p["LABEL_X"], 2), round(p["LABEL_Y"], 2)],
            "area": round(area_km2(geometry)),
            "aliases": _aliases(names + codes, p["NAME"]),
            "geometry": geometry,
        })
    features.sort(key=lambda f: f["name"])
    _drop_ambiguous(features)
    return {"source": "Natural Earth 1:110m (+1:50m small countries), public domain",
            "features": features, "background": background}


def build_us_states(folder: Path | None) -> dict:
    features = []
    for f in _load(folder, "ne_110m_admin_1_states_provinces"):
        p = f["properties"]
        if p["adm0_a3"] != "USA":
            continue
        fips = int(p["code_local"][2:])  # "US06" -> 6
        geometry = clean_geometry(f["geometry"], DECIMALS)
        names = [p.get(k) for k in STATE_FIELDS] + [f"{fips:02d}"]
        features.append({
            "id": p["postal"],
            "name": p["name"],
            "label": [round(p["longitude"], 2), round(p["latitude"], 2)],
            "area": round(area_km2(geometry)),
            "aliases": _aliases(names, p["name"]),
            "geometry": geometry,
        })
    features.sort(key=lambda f: f["name"])
    _drop_ambiguous(features)
    return {"source": "Natural Earth 1:110m admin-1, public domain", "features": features}


def main() -> None:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in (("world", build_world(folder)),
                       ("us_states", build_us_states(folder))):
        path = OUT / f"{name}.json"
        path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")),
                        encoding="utf-8")
        print(f"{path.relative_to(ROOT)}: {len(data['features'])} features, "
              f"{path.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
