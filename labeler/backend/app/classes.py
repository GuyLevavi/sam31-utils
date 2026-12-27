"""label_ui_kit: the classes an object can have, in YOLO order (the position is the class id)."""
import os

DEFAULT = "person,car,truck,bus,two_wheeler,other_vehicle"  # car includes vans


def yolo_classes() -> list[str]:
    """LABEL_UI_CLASSES=a,b,c replaces the list. Keep the order once labels were exported: it defines the ids."""
    names = [name.strip() for name in os.getenv("LABEL_UI_CLASSES", DEFAULT).split(",")]
    return list(dict.fromkeys(name for name in names if name))
