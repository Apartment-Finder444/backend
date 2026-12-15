import pandas as pd
import pytest

from src.geography import CAMPUS_LATITUDE, CAMPUS_LONGITUDE, campus_distances, haversine_miles


def test_same_point_is_zero():
    assert haversine_miles(41.7959, -88.0855, 41.7959, -88.0855) == pytest.approx(0)


def test_one_degree_of_latitude_is_about_69_miles():
    assert haversine_miles(41.7959, -88.0855, 42.7959, -88.0855) == pytest.approx(69.09, abs=0.1)


def test_one_degree_of_longitude_near_campus_is_about_51_miles():
    assert haversine_miles(41.7959, -88.0855, 41.7959, -87.0855) == pytest.approx(51.5, abs=0.3)


def test_chicago_to_new_york():
    assert haversine_miles(41.8781, -87.6298, 40.7128, -74.0060) == pytest.approx(712, abs=3)


def test_campus_to_chicago_loop():
    assert haversine_miles(CAMPUS_LATITUDE, CAMPUS_LONGITUDE, 41.8781, -87.6298) == pytest.approx(24.2, abs=0.5)


def test_distance_is_symmetric():
    forward = haversine_miles(41.0, -88.0, 44.9778, -93.2650)
    backward = haversine_miles(44.9778, -93.2650, 41.0, -88.0)
    assert forward == pytest.approx(backward)


def test_campus_distances_leaves_missing_coordinates_blank():
    frame = pd.DataFrame({"latitude": [CAMPUS_LATITUDE, None], "longitude": [CAMPUS_LONGITUDE, -88.0]})
    distances = campus_distances(frame)
    assert distances.iloc[0] == pytest.approx(0)
    assert pd.isna(distances.iloc[1])


def test_haversine_works_on_whole_arrays():
    import numpy as np
    latitudes = np.array([41.8781, 42.7959, 40.7128])
    longitudes = np.array([-87.6298, -88.0855, -74.0060])
    vectorised = haversine_miles(CAMPUS_LATITUDE, CAMPUS_LONGITUDE, latitudes, longitudes)
    expected = [haversine_miles(CAMPUS_LATITUDE, CAMPUS_LONGITUDE, a, b) for a, b in zip(latitudes, longitudes)]
    assert np.allclose(vectorised, expected)


def test_chicago_metro_is_a_radius_not_a_city_list():
    from src.geography import chicago_metro_mask
    frame = pd.DataFrame({
        "cityname": ["Lombard", "Gary", "Rockford", "Chicago", "Peoria"],
        "state": ["IL", "IN", "IL", "IL", "IL"],
        "latitude": [41.88, 41.59, 42.27, None, 40.69],
        "longitude": [-88.01, -87.35, -89.09, None, -89.59],
    })
    assert chicago_metro_mask(frame).tolist() == [True, True, False, False, False]


def test_coordinate_mismatch_strips_city_names():
    from src.geography import flag_coordinate_mismatches
    frame = pd.DataFrame({
        "cityname": ["Chicago", "Chicago", "Chicago", "Chicago "],
        "state": ["IL", "IL", "IL", "IL"],
        "latitude": [41.88, 41.89, 41.87, 37.0],
        "longitude": [-87.63, -87.62, -87.64, -89.2],
    })
    assert flag_coordinate_mismatches(frame).tolist() == [False, False, False, True]


def test_mismatched_coordinates_are_nulled_during_cleaning():
    from scripts.clean_data import clean_data
    rows = []
    for index, (city, latitude, longitude) in enumerate([
        ("Chicago", "41.88", "-87.63"), ("Chicago", "41.89", "-87.62"),
        ("Chicago", "41.87", "-87.64"), ("Chicago", "37.0", "-89.2"),
    ]):
        rows.append({
            "id": str(index), "category": "housing/rent/apartment", "title": f"Unit {index}", "body": f"Body {index}",
            "amenities": "Pool", "bathrooms": "1", "bedrooms": "1", "currency": "USD", "fee": "No",
            "has_photo": "No", "pets_allowed": "Cats", "price": str(1000 + index), "price_display": "$1,000",
            "price_type": "Monthly", "square_feet": "700", "address": None, "cityname": city, "state": "IL",
            "latitude": latitude, "longitude": longitude, "source": "RentLingo", "time": "1577359415",
        })
    kept, _ = clean_data(pd.DataFrame(rows))
    mismatched = kept.loc[kept["flag_coord_mismatch"]]
    assert len(mismatched) == 1
    assert mismatched[["latitude", "longitude"]].isna().all().all()
    assert campus_distances(mismatched).isna().all()
