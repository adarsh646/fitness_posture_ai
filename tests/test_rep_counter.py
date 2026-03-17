from core.rep_counter import RepCounter

def test_rep_counter():
    # Squat config: up > 160, down < 90
    counter = RepCounter(160, 90)
    
    # Initial state
    assert counter.count == 0
    assert counter.stage is None
    
    # Stand up
    count, stage = counter.update(170)
    assert count == 0
    assert stage == "up"
    
    # Squat down
    count, stage = counter.update(80)
    assert count == 1
    assert stage == "down"
    
    # Stand up again
    count, stage = counter.update(170)
    assert count == 1
    assert stage == "up"
    
    # Squat down again
    count, stage = counter.update(80)
    assert count == 2
    assert stage == "down"

if __name__ == "__main__":
    test_rep_counter()
    print("Rep counter tests passed!")
