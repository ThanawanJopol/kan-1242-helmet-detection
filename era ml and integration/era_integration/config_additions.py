# Add to ERA config.py. Everything is OFF by default: merging this changes nothing until a flag is set.
import os

HELMET_DETECTION_ENABLED = os.getenv("HELMET_DETECTION_ENABLED", "false").lower() == "true"
HELMET_MODEL_DIR = os.getenv("HELMET_MODEL_DIR", "")
HELMET_THRESHOLD = float(os.getenv("HELMET_THRESHOLD", "0.5"))   # take from recommended_threshold.json

WEAPON_DETECTION_ENABLED = os.getenv("WEAPON_DETECTION_ENABLED", "false").lower() == "true"
WEAPON_MODEL_DIR = os.getenv("WEAPON_MODEL_DIR", "")
WEAPON_THRESHOLD = float(os.getenv("WEAPON_THRESHOLD", "0.6"))

GESTURE_DETECTION_ENABLED = os.getenv("GESTURE_DETECTION_ENABLED", "false").lower() == "true"
GESTURE_CHECKPOINT = os.getenv("GESTURE_CHECKPOINT", "")
GESTURE_THRESHOLD = float(os.getenv("GESTURE_THRESHOLD", "0"))   # 0 = use the threshold stored in the checkpoint
THREAT_ALERT_COOLDOWN_S = float(os.getenv("THREAT_ALERT_COOLDOWN_S", "30"))
