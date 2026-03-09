import os
import numpy as np
import pandas as pd
import xgboost as xgb
from supabase import create_client, Client
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.metrics import classification_report, precision_recall_curve
from feature import generate_targeted_absences
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------
# 1. Configuration & Setup
# ---------------------------------------------------------
# Set these in your environment variables
SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY")

# ---------------------------------------------------------
# 2. Data Ingestion from Supabase
# ---------------------------------------------------------
def fetch_positive_sightings() -> pd.DataFrame:
    print("Fetching Lazuli Bunting sightings from Supabase...")
    supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
    
    # Fetch data
    # Note: You may need pagination if you have >1000 rows
    response = supabase.table("lazuli_bunting").select("latitude, longitude, observation_date").execute()
    
    df_positives = pd.DataFrame(response.data)
    df_positives['month'] = pd.to_datetime(df_positives['observation_date']).dt.month
    df_positives.drop(columns=['observation_date'], inplace=True)
    df_positives['label'] = 1 # Positive sighting
    print(f"Retrieved {len(df_positives)} positive sightings.")
    
    return df_positives

# ---------------------------------------------------------
# 3. Model Training & Evaluation
# ---------------------------------------------------------
def train_model():
    # Fetch and prepare data
    df_positives = fetch_positive_sightings()
    
    # Generate an equal number of background pseudo-absences (1:1 ratio)
    # You can tweak this ratio later to handle class imbalance if needed
    df_absences = generate_targeted_absences(df_positives, multiplier=1)
    
# Combine and shuffle
    df_master = pd.concat([df_positives, df_absences], ignore_index=True)
    df_master = df_master.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Create a spatial grid ID by rounding to 1 decimal place (~11km / 7 miles)
    # This groups sightings that occur in the same immediate area
    df_master['grid_id'] = df_master['latitude'].round(1).astype(str) + "_" + df_master['longitude'].round(1).astype(str)
    
    # Isolate features and target
    X = df_master[["latitude", "longitude", "month"]]
    y = df_master["label"]
    groups = df_master["grid_id"]
    
    # GroupShuffleSplit ensures all data from a specific grid_id 
    # goes entirely into train OR entirely into test.
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))
    
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    
    print(f"Training on {len(X_train)} points, testing on {len(X_test)} points...")
    
    # FIX 3: Heavily regularized model parameters
    model = xgb.XGBClassifier(
        objective="binary:logistic",
        max_depth=3,             # Reduced from 6 to prevent microscopic bounding boxes
        min_child_weight=15,     # A node must affect at least 15 samples to be created
        learning_rate=0.05,      # Slower learning rate to compensate for shallower trees
        n_estimators=150,
        eval_metric="logloss",
        use_label_encoder=False 
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate
    print("\n--- Model Evaluation ---")

    print("\n--- Step 1: Default Evaluation (Threshold = 0.50) ---")
    # predict() defaults to a 0.5 threshold
    default_predictions = model.predict(X_test)
    print(classification_report(y_test, default_predictions, target_names=["Absence (0)", "Presence (1)"]))

    print("\n--- Step 2: Optimizing the Decision Threshold ---")
    # predict_proba returns a 2D array. We want column 1 (Probability of Presence)
    y_probs = model.predict_proba(X_test)[:, 1]

    # Generate precisions, recalls, and the corresponding thresholds
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_probs)

    # Calculate F1 score for every single threshold
    # np.divide safely handles division by zero if precision+recall = 0
    f1_scores = np.divide(
        2 * (precisions * recalls), 
        (precisions + recalls), 
        out=np.zeros_like(precisions), 
        where=(precisions + recalls) != 0
    )

    # Locate the threshold that yields the highest F1 score
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx]

    print(f"Optimal Probability Threshold Found: {optimal_threshold:.4f}")

    print(f"\n--- Step 3: Evaluation with Optimal Threshold ({optimal_threshold:.4f}) ---")
    # Apply the new threshold: if probability >= optimal_threshold, it's a 1, else 0
    y_pred_optimal = (y_probs >= optimal_threshold).astype(int)

    print(classification_report(y_test, y_pred_optimal, target_names=["Absence (0)", "Presence (1)"]))



#    predictions = model.predict(X_test)
#    print(classification_report(y_test, predictions, target_names=["Absence (0)", "Presence (1)"]))
    
    # ---------------------------------------------------------
    # 5. Model Serialization
    # ---------------------------------------------------------
    output_filename = "models/lazuli_bunting_xgboost.json"
    model.save_model(output_filename)
    print(f"\nSuccess! Model saved to {output_filename}")

if __name__ == "__main__":
    train_model()