"""Country names -> ISO 3166-1 alpha-3 codes, so a question about a whole country ("fires in Canada") queries
FIRMS for that country instead of geocoding the name to a single point (or failing and falling back to the
default region). Uses pycountry when it is installed (every country); otherwise the built-in table below."""
from __future__ import annotations

import re

_BUILTIN = {
    "afghanistan": "AFG", "albania": "ALB", "algeria": "DZA", "angola": "AGO", "argentina": "ARG",
    "armenia": "ARM", "australia": "AUS", "austria": "AUT", "azerbaijan": "AZE", "bangladesh": "BGD",
    "belarus": "BLR", "belgium": "BEL", "belize": "BLZ", "benin": "BEN", "bhutan": "BTN", "bolivia": "BOL",
    "bosnia and herzegovina": "BIH", "botswana": "BWA", "brazil": "BRA", "bulgaria": "BGR",
    "burkina faso": "BFA", "burundi": "BDI", "cambodia": "KHM", "cameroon": "CMR", "canada": "CAN",
    "central african republic": "CAF", "chad": "TCD", "chile": "CHL", "china": "CHN", "colombia": "COL",
    "congo": "COG", "democratic republic of the congo": "COD", "dr congo": "COD", "costa rica": "CRI",
    "croatia": "HRV", "cuba": "CUB", "cyprus": "CYP", "czech republic": "CZE", "czechia": "CZE",
    "denmark": "DNK", "dominican republic": "DOM", "ecuador": "ECU", "egypt": "EGY", "el salvador": "SLV",
    "eritrea": "ERI", "estonia": "EST", "eswatini": "SWZ", "ethiopia": "ETH", "fiji": "FJI", "finland": "FIN",
    "france": "FRA", "gabon": "GAB", "gambia": "GMB", "georgia": "GEO", "germany": "DEU", "ghana": "GHA",
    "greece": "GRC", "guatemala": "GTM", "guinea": "GIN", "guyana": "GUY", "haiti": "HTI", "honduras": "HND",
    "hungary": "HUN", "iceland": "ISL", "india": "IND", "indonesia": "IDN", "iran": "IRN", "iraq": "IRQ",
    "ireland": "IRL", "israel": "ISR", "italy": "ITA", "ivory coast": "CIV", "cote d'ivoire": "CIV",
    "jamaica": "JAM", "japan": "JPN", "jordan": "JOR", "kazakhstan": "KAZ", "kenya": "KEN", "kuwait": "KWT",
    "kyrgyzstan": "KGZ", "laos": "LAO", "latvia": "LVA", "lebanon": "LBN", "lesotho": "LSO", "liberia": "LBR",
    "libya": "LBY", "lithuania": "LTU", "luxembourg": "LUX", "madagascar": "MDG", "malawi": "MWI",
    "malaysia": "MYS", "maldives": "MDV", "mali": "MLI", "mauritania": "MRT", "mexico": "MEX",
    "moldova": "MDA", "mongolia": "MNG", "montenegro": "MNE", "morocco": "MAR", "mozambique": "MOZ",
    "myanmar": "MMR", "burma": "MMR", "namibia": "NAM", "nepal": "NPL", "netherlands": "NLD",
    "new zealand": "NZL", "nicaragua": "NIC", "niger": "NER", "nigeria": "NGA", "north korea": "PRK",
    "north macedonia": "MKD", "norway": "NOR", "oman": "OMN", "pakistan": "PAK", "panama": "PAN",
    "papua new guinea": "PNG", "paraguay": "PRY", "peru": "PER", "philippines": "PHL", "poland": "POL",
    "portugal": "PRT", "qatar": "QAT", "romania": "ROU", "russia": "RUS", "russian federation": "RUS",
    "rwanda": "RWA", "saudi arabia": "SAU", "senegal": "SEN", "serbia": "SRB", "sierra leone": "SLE",
    "singapore": "SGP", "slovakia": "SVK", "slovenia": "SVN", "somalia": "SOM", "south africa": "ZAF",
    "south korea": "KOR", "korea": "KOR", "south sudan": "SSD", "spain": "ESP", "sri lanka": "LKA",
    "sudan": "SDN", "suriname": "SUR", "sweden": "SWE", "switzerland": "CHE", "syria": "SYR",
    "taiwan": "TWN", "tajikistan": "TJK", "tanzania": "TZA", "thailand": "THA", "timor-leste": "TLS",
    "east timor": "TLS", "togo": "TGO", "tunisia": "TUN", "turkey": "TUR", "turkiye": "TUR",
    "turkmenistan": "TKM", "uganda": "UGA", "ukraine": "UKR", "united arab emirates": "ARE", "uae": "ARE",
    "united kingdom": "GBR", "uk": "GBR", "great britain": "GBR", "britain": "GBR", "england": "GBR",
    "united states": "USA", "united states of america": "USA", "usa": "USA",
    "uruguay": "URY", "uzbekistan": "UZB", "venezuela": "VEN", "vietnam": "VNM", "viet nam": "VNM",
    "yemen": "YEM", "zambia": "ZMB", "zimbabwe": "ZWE",
}


def _clean(name: str) -> str:
    n = re.sub(r"[^a-z' -]", " ", (name or "").lower())
    n = re.sub(r"^\s*the\s+", "", n)
    return re.sub(r"\s+", " ", n).strip()


def country_code(name: str | None) -> str | None:
    """ISO alpha-3 code if `name` names a whole country (not a town or region), else None."""
    if not name:
        return None
    n = _clean(name)
    if not n:
        return None
    if n in _BUILTIN:
        return _BUILTIN[n]
    try:
        import pycountry

        for c in pycountry.countries:
            names = {c.name.lower(), getattr(c, "common_name", "").lower(), getattr(c, "official_name", "").lower()}
            if n in names:
                return c.alpha_3
    except Exception:  # noqa: BLE001 - pycountry is optional
        pass
    return None
