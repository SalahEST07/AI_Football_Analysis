import supervision as sv

# Initialize ByteTrack tracker
tracker = sv.ByteTrack()


def track_objects(detections_sv):
    """
    Apply tracking on detections
    """
    tracked = tracker.update_with_detections(detections_sv)
    return tracked
