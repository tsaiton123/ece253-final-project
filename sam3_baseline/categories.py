"""Shared current research labels; historical demo outputs keep their labels."""

LABEL_SCHEMA = "road_car_building_traffic_light_v2"
PROMPTS = ["car", "building", "traffic light"]
CATEGORIES = [{"id": index, "name": name} for index, name in enumerate(PROMPTS, 1)]
