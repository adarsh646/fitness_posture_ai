def feedback(elbow_angle):
    if elbow_angle > 160:
        return "Lower the bar"
    if elbow_angle < 70:
        return "Do not overextend"
    return "Good rep"
