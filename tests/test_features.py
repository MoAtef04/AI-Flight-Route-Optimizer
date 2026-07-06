from flight_route_ai.features import calculate_segment_performance, haversine_km


def test_haversine_positive():
    assert haversine_km(30, 31, 31, 32) > 0


def test_segment_performance_outputs():
    values = calculate_segment_performance(100, 90, 30, 270)
    assert len(values) == 5
    assert values[3] > 0
