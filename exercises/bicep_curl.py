def feedback(elbow_angle):
    if elbow_angle > 150:
        return "Curl the weight up"
    if elbow_angle < 40:
        return "Do not lock elbow"
    return "Good curl"
