import os
from fastapi import FastAPI, HTTPException
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, lit
from pyspark.ml.pipeline import PipelineModel

# --- Configuration ---
MODEL_PATH = "/data/model"
PROCESSED_DATA_PATH = "/data/processed/als_input.parquet"
TOP_N_RECOMMENDATIONS = 10

# --- Global Variables ---
# These will be initialized on startup
spark: SparkSession = None
model: PipelineModel = None
all_games: DataFrame = None
user_interactions: DataFrame = None

# --- FastAPI Application ---
app = FastAPI(
    title="SteamScaler Recommendation API",
    description="An API to serve real-time game recommendations.",
    version="1.0.0"
)

# --- Lifespan Events (Startup & Shutdown) ---
@app.on_event("startup")
def startup_event():
    """
    Initializes Spark, loads the model, and prepares the data.
    This runs only once when the API server starts.
    """
    global spark, model, all_games, user_interactions
    print("Starting up: Initializing Spark and loading model...")

    spark = SparkSession.builder.appName("SteamRecommendationAPI").getOrCreate()
    
    # Load the trained pipeline model from the persistent volume
    try:
        model = PipelineModel.load(MODEL_PATH)
    except Exception as e:
        print(f"FATAL: Could not load model from {MODEL_PATH}. Error: {e}")
        # In a real app, you might want a more robust way to handle this
        raise RuntimeError("Failed to load the recommendation model.") from e

    # Load the processed data to get a list of all games and user history
    processed_df = spark.read.parquet(PROCESSED_DATA_PATH)
    
    # Create a distinct list of all games available for recommendations
    all_games = processed_df.select("game_name").distinct().cache()
    
    # Keep a record of user-game interactions to avoid recommending already played games
    user_interactions = processed_df.select("user_id", "game_name").cache()
    
    print(f"Startup complete. Model loaded. Total unique games: {all_games.count()}")


@app.on_event("shutdown")
def shutdown_event():
    """
    Stops the Spark session gracefully when the API shuts down.
    """
    if spark:
        print("Shutting down Spark session...")
        spark.stop()

# --- API Endpoints ---
@app.get("/recommend/{user_id}")
def get_recommendations(user_id: str):
    """
    Generates game recommendations for a specific user.
    """
    if not model or not spark:
        raise HTTPException(status_code=503, detail="Model is not available.")

    # 1. Find all games the user has already interacted with
    seen_games = user_interactions.filter(col("user_id") == user_id).select("game_name")

    # 2. Find all games the user has NOT interacted with (the candidates for recommendation)
    # We use a left_anti join to find games in `all_games` that are not in `seen_games`.
    unseen_games = all_games.join(seen_games, on="game_name", how="left_anti")

    # 3. Create a DataFrame with the user_id for each unseen game to make predictions
    predict_df = unseen_games.withColumn("user_id", lit(user_id))

    # 4. Use the model to predict the 'Preference_Score' for each unseen game
    # The model's transform method will also handle the StringIndexing automatically.
    predictions = model.transform(predict_df)

    # 5. Get the top N recommendations
    top_recommendations = predictions.orderBy(col("prediction").desc()).limit(TOP_N_RECOMMENDATIONS)
    
    # 6. Collect the results and format the response
    recommended_games = [row.game_name for row in top_recommendations.collect()]
    
    return {"user_id": user_id, "recommendations": recommended_games}