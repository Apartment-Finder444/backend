import pandas as pd
import pytest

from scripts.clean_data import PRICE_CEILING, PRICE_FLOOR, mark_rejections, monthly_prices, repost_duplicates


def listing(**overrides):
    row = {
        "id": "1",
        "title": "One BR in Lisle",
        "body": "Nice place.",
        "price": "1000",
        "price_type": "Monthly",
        "bedrooms": "1",
        "bathrooms": "1",
        "square_feet": "700",
        "latitude": "41.79",
        "longitude": "-88.08",
        "source": "RentLingo",
    }
    row.update(overrides)
    return row


def test_weekly_rent_converted_to_monthly():
    frame = pd.DataFrame([listing(price="300", price_type="Weekly"), listing(id="2")])
    prices, weekly = monthly_prices(frame)
    assert prices.iloc[0] == pytest.approx(300 * 52 / 12)
    assert prices.iloc[1] == 1000
    assert weekly.tolist() == [True, False]


def test_repost_of_same_unit_detected_by_title_or_body():
    frame = pd.DataFrame([
        listing(id="1"),
        listing(id="2", source="RentDigs.com"),
        listing(id="3", title="Different title", body="Nice place."),
        listing(id="4", title="Another title", body="Different body"),
        listing(id="5", price="1100"),
    ])
    assert repost_duplicates(frame).tolist() == [False, True, True, False, False]


def test_rejection_reasons():
    frame = pd.DataFrame([
        listing(id="1"),
        listing(id="1"),
        listing(id="3", price="150", square_feet="701"),
        listing(id="4", price=str(PRICE_CEILING + 1), square_feet="702"),
        listing(id="5", price=None, square_feet="703"),
        listing(id="6", price_type="Monthly|Weekly", square_feet="704"),
        listing(id="7", price="5000", price_type="Weekly", square_feet="705"),
        listing(id="8", price=str(PRICE_FLOOR), square_feet="706"),
    ])
    reasons = mark_rejections(frame).tolist()
    assert reasons[0] is pd.NA
    assert reasons[1] == "exact_duplicate"
    assert reasons[2] == "implausible_price"
    assert reasons[3] == "implausible_price"
    assert reasons[4] == "missing_price"
    assert reasons[5] == "ambiguous_price_period"
    assert reasons[6] == "implausible_price"
    assert reasons[7] is pd.NA


def test_keyword_skip_uses_word_boundaries():
    from scripts.clean_data import body_price_contradicts
    assert body_price_contradicts(1000, "Located downtown. Rent is $12,000 for this unit.")
    assert body_price_contradicts(1000, "New carpet throughout. Rent is $12,000 for this unit.")
    assert body_price_contradicts(1000, "Free coffee bar. Rent is $12,000 for this unit.")
    assert not body_price_contradicts(1000, "Pet rent is $12,000 for this unit.")


def test_suspect_price_bounds_sit_below_the_rejection_ceiling():
    from scripts.clean_data import PRICE_BOUNDS
    assert all(high < PRICE_CEILING for _, high in PRICE_BOUNDS.values())
    assert all(low >= PRICE_FLOOR for low, _ in PRICE_BOUNDS.values())


def test_exact_duplicate_ignores_id_and_timestamp():
    first = {**listing(id="1"), "time": "1577359415"}
    second = {**listing(id="2"), "time": "1577359999"}
    reasons = mark_rejections(pd.DataFrame([first, second])).tolist()
    assert reasons[0] is pd.NA
    assert reasons[1] == "exact_duplicate"


def test_repost_check_compares_numbers_not_text():
    frame = pd.DataFrame([listing(id="1", price="1500"), listing(id="2", price="1500.0", source="Other")])
    assert repost_duplicates(frame).tolist() == [False, True]


def test_body_contradiction_uses_monthly_price_for_weekly_listings():
    frame = pd.DataFrame([listing(price="100", price_type="Weekly", body="Monthly rent is $4,000 for this unit.")])
    assert mark_rejections(frame).tolist()[0] is pd.NA
