"""Shared current research labels; historical demo outputs keep their labels."""

LABEL_SCHEMA = "road_car_building_traffic_light_sign_v3"
PROMPTS = ["car", "building", "traffic light", "sign"]
CATEGORIES = [{"id": index, "name": name} for index, name in enumerate(PROMPTS, 1)]

# Explicit opt-in for the self-collected batch with tree annotations. Keep the
# four-class defaults stable for existing pilot/ACDC runs and their fingerprints.
TREE_LABEL_SCHEMA = "road_car_building_traffic_light_sign_tree_v4"
TREE_PROMPTS = [*PROMPTS, "tree"]
TREE_CATEGORIES = [{"id": index, "name": name} for index, name in enumerate(TREE_PROMPTS, 1)]
ANNOTATION_SCHEMAS = {LABEL_SCHEMA: CATEGORIES, TREE_LABEL_SCHEMA: TREE_CATEGORIES}
