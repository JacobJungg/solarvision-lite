from src.solarvision.scoring.suitability import simple_suitability

def test_simple_suitability_monotonic():
    s1,_ = simple_suitability(500, 0.7, 0.4)
    s2,_ = simple_suitability(4000, 0.9, 0.1)
    assert s2 > s1
