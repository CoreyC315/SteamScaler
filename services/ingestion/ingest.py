import os
import subprocess
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, log, lit

# configuration

# This target directory inside the k8s persistant volume mount. 
DATA_DIR = "/data/raw/"
KAGGLE_DATASET = "antonkozyriev/game-recommendations-on-steam"
UNZIPPED_CSV_PATH = os.path.join(DATA_DIR, "steam_games.csv")
# Target path for the processed, cleaned, and transformed parquet data
PROCESSED_DATA_PATH = "/data/processed/als_input.parquet" 


def download_data():
    """Authenticates using K8s secrets and runs the kaggle CLI command."""

    # 1. Ensure the target directory does exist or not
    os.makedirs(DATA_DIR, exist_ok=True)

    # 2. Define the shell command to download and unzip
    # -d flag for teh specfic dataset
    # -p for the download path
    # --unzip=False becuase we want to handle the unzipping manually
    # Because it is big and can break the pod
    download_command = [
        "kaggle", "datasets", "download",
        "-d", KAGGLE_DATASET,
        "-p", DATA_DIR,
        "--unzip", "False" #we will unzip next
    ]

# 3. Execute the command
    print(f"Starting download of {KAGGLE_DATASET}...")
    try:
        # We use subprocess.run for simple command execution
        subprocess.run(download_command, check=True) 
        print("Download successful!")
        
    except subprocess.CalledProcessError as e:
        print(f"Kaggle download failed: {e}")
        raise


def unzip_data(zip_filename, target_dir):
    """Executes the shell 'unzip' command to decompress the dataset"""

    # 1. Define the command list
    # The command is: unzip [zip_filename] -d [target_dir]
    # '-d' flag specifies the destination directory
    unzip_command = ["unzip", zip_filename, "-d", target_dir]

    print(f"Starting unzipping of {zip_filename}...")
    try:
        # check=True raises an error if command fails
        subprocess.run(unzip_command, check=True)
        print("Unzipping successful!")
    except subprocess.CalledProcessError as e:
        print(f"Unzipping failed: {e}")
        raise


def transform_data():
    """
    1. Initializes Spark.
    2. Loads the large CSV data.
    3. Prunes (filters) users and games with low interaction counts.
    4. Calculates the combined logarithmic Preference Score.
    5. Writes the final DataFrame to a Parquet file for model training.
    """
    print("Starting data transformation using PySpark...")
    spark = SparkSession.builder.appName("SteamDataIngest").getOrCreate()

    # Load the unzipped CSV file
    # The schema is assumed to be: user_id, game_name, action, hours_played
    try:
        df = spark.read.csv(
            UNZIPPED_CSV_PATH, 
            header=True, 
            inferSchema=True
        ).withColumnRenamed("hours_played", "playtime_hours")
        
        # We only care about rows where action is 'purchase' or 'play'
        df = df.filter(col("action").isin(["purchase", "play"]))

        # --- Pruning Logic (Filter out users/games with < 10 interactions) ---

        MIN_INTERACTIONS = 10
        print(f"Initial row count: {df.count():,}")

        # Prune low-interaction Users
        user_counts = df.groupBy("user_id").agg(count("*").alias("user_count"))
        valid_users = user_counts.filter(col("user_count") >= MIN_INTERACTIONS).select("user_id")
        df_pruned = df.join(valid_users, on="user_id", how="inner")

        # Prune low-interaction Games
        game_counts = df_pruned.groupBy("game_name").agg(count("*").alias("game_count"))
        valid_games = game_counts.filter(col("game_count") >= MIN_INTERACTIONS).select("game_name")
        df_pruned = df_pruned.join(valid_games, on="game_name", how="inner")

        print(f"Row count after pruning (>= {MIN_INTERACTIONS} interactions): {df_pruned.count():,}")
        
        # --- Preference Score Calculation ---
        
        # 1. Calculate the 'Purchase_Value' (1 for purchase, 0 otherwise)
        df_scored = df_pruned.withColumn(
            "purchase_value",
            (col("action") == "purchase").cast("integer")
        )
        
        # 2. Calculate the 'Playtime_Value' using log transformation
        # hours_played + 1 is divided by 1.0 to ensure a float result before log()
        # hours_played + 1 is what should be passed to log
        playtime_log = log(col("playtime_hours") + 1.0)
        
        # 3. Combine the two values to get the final Preference Score
        # Preference_Score = 1(for purchase) + ln(hours_played + 1)
        df_scored = df_scored.withColumn(
            "Preference_Score",
            col("purchase_value") + playtime_log
        )

        # Select only the columns needed for ALS: user_id, game_name, Preference_Score
        final_df = df_scored.select("user_id", "game_name", "Preference_Score")

        # --- Write Final Data ---
        print(f"Writing final ALS input data to {PROCESSED_DATA_PATH}...")
        # Overwrite mode for idempotent runs, partitioning is not necessary for this small data set
        final_df.write.mode("overwrite").parquet(PROCESSED_DATA_PATH)
        print("Data transformation and ingestion complete!")

    except Exception as e:
        print(f"An error occurred during PySpark data transformation: {e}")
        spark.stop()
        raise

    finally:
        spark.stop()


if __name__ == "__main__":
    # The K8s Secret ensures your credentials are in the environment,
    # so the Kaggle CLI is ready to run once the script starts.
    # Assumes data download and unzip steps have been run successfully.
    # download_data() 
    # unzip_data(os.path.join(DATA_DIR, "game-recommendations-on-steam.zip"), DATA_DIR)

    # Start the data processing pipeline
    transform_data()
