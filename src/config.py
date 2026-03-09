# src/config.py

# Bounding boxes encompassing the 26 target states
REGION_BOUNDS = {
    "contiguous_states": {
        "lat_min": 24.5,   # Southern tip of Florida
        "lat_max": 49.4,   # Northern US border (WA/ND/MN)
        "lon_min": -124.8, # Pacific coast (CA/WA/OR)
        "lon_max": -74.5,  # Eastern edge of Maryland/Pennsylvania
        "weight": 0.90     # Allocate 90% of pseudo-absences here
    },
    "alaska": {
        "lat_min": 51.2,   # Southern Alaskan islands
        "lat_max": 71.5,   # Northern tip (Point Barrow)
        "lon_min": -180.0, # Westernmost Aleutian islands
        "lon_max": -129.9, # Eastern border of Alaska
        "weight": 0.10     # Allocate 10% of pseudo-absences here
    }
}