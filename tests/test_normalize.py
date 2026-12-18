from morphospace.ingest.geo_iso import COUNTRY_NAMES, ISO_NUMERIC
from morphospace.ingest.normalize import (
    GOOGLE_GEO,
    audience_type,
    country_from_name,
    geo_code,
    money,
    store_app_id,
)


def test_geo_code_iso_and_google_constants():
    assert geo_code("vn") == "VN"
    assert geo_code(" us ") == "US"
    assert geo_code("geoTargetConstants/2840") == "US"
    assert geo_code("2704") == "VN"
    assert geo_code("geoTargetConstants/9999999") is None
    assert geo_code(None) is None
    assert geo_code("") is None
    assert geo_code("UK") == "GB"


def test_money_units():
    assert money("5000", "cents") == 50.0
    assert money(60_000_000, "micros") == 60.0
    assert money("12.5", "unit") == 12.5
    assert money(None, "cents") is None
    assert money("", "micros") is None


def test_audience_type_priority():
    assert audience_type(advantage=True, custom=True, interest=True) == "advantage"
    assert audience_type(lookalike=True, interest=True) == "lookalike"
    assert audience_type(custom=True) == "custom"
    assert audience_type(interest=True) == "interest"
    assert audience_type() == "broad"


def test_google_geo_full_iso_table():
    # criterion quốc gia = 2000 + ISO numeric ⇒ nước ngoài bảng tay cũ không còn thành ZZ/None
    assert geo_code("2040") == "AT" and geo_code("geoTargetConstants/2756") == "CH"
    assert geo_code("2372") == "IE" and geo_code("2398") == "KZ" and geo_code("2158") == "TW"
    assert len(ISO_NUMERIC) == len(GOOGLE_GEO) == 249 == len(set(ISO_NUMERIC.values()))
    assert geo_code("1023191") is None  # id thành phố, không phải quốc gia


def test_country_from_name_ga4_variants():
    cases = {
        "Vietnam": "VN", "Austria": "AT", "Czechia": "CZ", "Türkiye": "TR", "Turkey": "TR",
        "United Kingdom": "GB", "South Korea": "KR", "Côte d’Ivoire": "CI", "St. Lucia": "LC",
        "Bosnia & Herzegovina": "BA", "Myanmar (Burma)": "MM", "Congo - Kinshasa": "CD", "Macao": "MO",
        "united states": "US", "US": "US",
    }  # fmt: skip
    assert {k: country_from_name(k) for k in cases} == cases
    assert country_from_name("(not set)") is None and country_from_name("Atlantis") is None
    assert set(COUNTRY_NAMES) == set(ISO_NUMERIC)


def test_store_app_id():
    assert store_app_id("https://apps.apple.com/us/app/foo/id123456?mt=8") == "123456"
    assert store_app_id("https://apps.apple.com/app/id123") == "123"
    assert store_app_id("https://play.google.com/store/apps/details?id=com.x.y&hl=en") == "com.x.y"
    assert store_app_id(None) is None and store_app_id("https://example.com") is None
