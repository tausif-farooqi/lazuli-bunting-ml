# src/features.py
import numpy as np
import pandas as pd
from config import REGION_BOUNDS

def generate_targeted_absences(df_positives: pd.DataFrame, multiplier: int = 1) -> pd.DataFrame:
    """
    Generates pseudo-absences within a specific radius of known positive sightings
    to force the model to learn fine-grained spatial differences.
    """
    print("Generating targeted pseudo-absences near known sightings...")
    absences = []
    
    # Iterate through each real sighting to generate nearby "decoys"
    for _, row in df_positives.iterrows():
        for _ in range(multiplier):
            # Generate a random offset between 0.1 and 1.5 degrees (~7 to 100 miles)
            # This pushes the 0 outside the immediate hotspot, but keeps it in the region
            lat_offset = np.random.uniform(0.1, 1.5) * np.random.choice([-1, 1])
            lon_offset = np.random.uniform(0.1, 1.5) * np.random.choice([-1, 1])
            
            # We can also generate temporal absences: same location, wrong time of year
            # Shift the month by 3-6 months to teach the model about migration
            month_shift = np.random.choice([3, 4, 5, 6])
            wrong_month = ((row['month'] + month_shift - 1) % 12) + 1
            
            # Create a spatial decoy (nearby, same month)
            absences.append({
                "latitude": row['latitude'] + lat_offset,
                "longitude": row['longitude'] + lon_offset,
                "month": row['month'],
                "label": 0
            })
            
            # Create a temporal decoy (same spot, wrong month)
            absences.append({
                "latitude": row['latitude'],
                "longitude": row['longitude'],
                "month": wrong_month,
                "label": 0
            })
            
    df_absences = pd.DataFrame(absences)
    
    # Drop duplicates in case offsets overlap exactly
    return df_absences.drop_duplicates()