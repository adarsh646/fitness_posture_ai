def feedback(knee_angle, hip_angle):
    if knee_angle > 160:
        return "Go lower"
    if hip_angle < 150:
        return "Keep your back straight"
    return "Good squat"
