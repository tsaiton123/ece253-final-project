"""Shared current research labels; historical demo outputs keep their labels."""

LABEL_SCHEMA = "road_car_building_traffic_light_sign_v3"
PROMPTS = ["car", "building", "traffic light", "sign"]
CATEGORIES = [{"id": index, "name": name} for index, name in enumerate(PROMPTS, 1)]
