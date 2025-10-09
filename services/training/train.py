import os
from pyspark.sql import SparkSession
from pyspark.ml.recommendation import ALS
from pyspark.ml.feature import StringIndexer
from pyspark.ml.pipeline import Pipeline, PipelineModel

# Define file paths
PROCESSED_DATA_PATH = "/data/processed/als_input.parquet"
MODEL_PATH = "/data/model"

def train_model():
    """
    Loads processed data and trains an ALS recommendation model.
    The trained model and necessary transformers are saved to the PVC.
    """
    print("Starting model training job...")
    spark = SparkSession.builder.appName("SteamModelTraining").getOrCreate()

    try:
        # 1. Load the processed data
        print(f"Loading processed data from {PROCESSED_DATA_PATH}...")
        processed_df = spark.read.parquet(PROCESSED_DATA_PATH)

        # 2. Data Preparation: Convert string IDs to numeric IDs
        # ALS requires integer IDs for users and items, not strings.
        # We use StringIndexer to create these numeric columns.
        user_indexer = StringIndexer(inputCol="user_id", outputCol="user_id_numeric", handleInvalid="skip")
        game_indexer = StringIndexer(inputCol="game_name", outputCol="game_id_numeric", handleInvalid="skip")

        # 3. Initialize the ALS Model
        # These are hyperparameters you can tune later.
        als = ALS(
            maxIter=10,
            regParam=0.1,
            rank=20,
            userCol="user_id_numeric",
            itemCol="game_id_numeric",
            ratingCol="Preference_Score",
            coldStartStrategy="drop", # Don't recommend for new users/items
            implicitPrefs=True # Our preference score is implicit, not an explicit 1-5 rating
        )
        
        # 4. Create and Train the Pipeline
        # A pipeline chains the indexers and the ALS model together.
        pipeline = Pipeline(stages=[user_indexer, game_indexer, als])
        
        print("Training the ALS model pipeline...")
        model = pipeline.fit(processed_df)

        # 5. Save the entire trained pipeline model
        # This saves the ALS model AND the StringIndexers, which are crucial for inference later.
        print(f"Saving trained model to {MODEL_PATH}...")
        # Overwrite to ensure idempotency
        model.write().overwrite().save(MODEL_PATH)
        
        print("Model training and saving complete!")

    except Exception as e:
        print(f"An error occurred during model training: {e}")
        spark.stop()
        raise

    finally:
        spark.stop()


if __name__ == "__main__":
    train_model()