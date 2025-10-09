import os
import subprocess
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, log, lit

# configuration

# This target directory inside the k8s persistant volume mount. 
DATA_DIR = "/data/raw/"
KAGGLE_DATASET = "tamber/steam-video-games"
UNZIPPED_CSV_PATH = os.path.join(DATA_DIR, "steam-200k.csv")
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
    unzip_command = ["unzip", "-o", zip_filename, "-d", target_dir]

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
    2. Loads the large, headerless CSV data.
    3. Prunes (filters) users and games with low interaction counts.
    4. Calculates the combined logarithmic Preference Score.
    5. Writes the final DataFrame to a Parquet file for model training.
    """
    print("Starting data transformation using PySpark...")
    spark = SparkSession.builder.appName("SteamDataIngest").getOrCreate()

    # Define the expected column names
    column_names = ["user_id", "game_name", "action", "playtime_hours", "unused"]

    try:
        # 1. Load the headerless CSV and assign column names
        df = spark.read.csv(
            UNZIPPED_CSV_PATH,
            header=False  # Tell Spark there's no header
        ).toDF(*column_names) # Assign the correct names

        # 2. Drop the unused column
        df = df.drop("unused")

        # The rest of your script logic remains the same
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
        df_scored = df_pruned.withColumn(
            "purchase_value",
            (col("action") == "purchase").cast("integer")
        )
        
        playtime_log = log(col("playtime_hours") + 1.0)
        
        df_scored = df_scored.withColumn(
            "Preference_Score",
            col("purchase_value") + playtime_log
        )

        final_df = df_scored.select("user_id", "game_name", "Preference_Score")

        # --- Write Final Data ---
        print(f"Writing final ALS input data to {PROCESSED_DATA_PATH}...")
        final_df.write.mode("overwrite").parquet(PROCESSED_DATA_PATH)
        print("✅ v1.2: Data transformation and ingestion complete!")

    except Exception as e:
        print(f"An error occurred during PySpark data transformation: {e}")
        spark.stop()
        raise

    finally:
        spark.stop()

# --- Helper function to find the downloaded zip file ---
def find_zip_file(directory, dataset_name):
    """Finds the downloaded zip file by looking for the dataset name."""
    # Kaggle filenames usually start with the dataset name slug
    expected_prefix = dataset_name.split('/')[-1]
    for filename in os.listdir(directory):
        if filename.startswith(expected_prefix) and filename.endswith(".zip"):
            return os.path.join(directory, filename)
    raise FileNotFoundError(f"Could not find zip file in {directory} for dataset {dataset_name}")

# --- Main Orchestration Block ---
if __name__ == "__main__":
    try:
        # 1. DOWNLOAD DATA
        download_data()
        
        # 2. FIND AND UNZIP DATA
        zip_file_path = find_zip_file(DATA_DIR, KAGGLE_DATASET)
        unzip_data(zip_file_path, DATA_DIR)

        # 3. TRANSFORM AND SAVE PROCESSED DATA
        transform_data()

    except Exception as e:
        print(f"FATAL: SteamScaler Ingestion Job failed. {e}")
        # The 'raise' in the functions already ensures the pod fails,
        # but a final message is useful.
