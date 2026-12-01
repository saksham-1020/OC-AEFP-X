def safety_level_from_hi(hi):
    """
    Aerospace-style safety classification
    """

    if hi > 0.80:
        return "S0_NORMAL"
    elif hi > 0.60:
        return "S1_ADVISORY"
    elif hi > 0.40:
        return "S2_MAINTENANCE_REQUIRED"
    else:
        return "S3_UNSAFE_OPERATION"
