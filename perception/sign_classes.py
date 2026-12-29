"""What SignNet expects and what its answers mean. Plain data, no PyTorch."""

from __future__ import annotations

INPUT_SIZE = 40
NUM_SIGN_CLASSES = 43
BACKGROUND_ID = 43

# Index = official GTSRB class id.
SIGN_NAMES: tuple[str, ...] = (
    "Speed limit 20", "Speed limit 30", "Speed limit 50", "Speed limit 60",
    "Speed limit 70", "Speed limit 80", "End of speed limit 80", "Speed limit 100",
    "Speed limit 120", "No overtaking", "No overtaking for trucks",
    "Right of way at next intersection", "Priority road", "Yield", "Stop",
    "No vehicles", "No trucks", "No entry", "General caution",
    "Dangerous curve left", "Dangerous curve right", "Double curve", "Bumpy road",
    "Slippery road", "Road narrows on the right", "Road work", "Traffic signals",
    "Pedestrians", "Children crossing", "Bicycles crossing", "Ice or snow",
    "Wild animals crossing", "End of all limits", "Turn right ahead",
    "Turn left ahead", "Ahead only", "Straight or right", "Straight or left",
    "Keep right", "Keep left", "Roundabout", "End of no overtaking",
    "End of no overtaking for trucks",
)

STOP_ID = 14
YIELD_ID = 13
SPEED_LIMITS_KMH: dict[int, int] = {0: 20, 1: 30, 2: 50, 3: 60, 4: 70, 5: 80, 7: 100, 8: 120}
