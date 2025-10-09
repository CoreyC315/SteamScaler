from pyspark.sql import SparkSession

# Path to the processed data written by the ingestion job
PROCESSED_DATA_PATH = "/data/processed/als_input.parquet"

def verify_data():
    """
    Reads the processed Parquet data and prints its schema and a sample of rows.
    """
    print(f"Starting verification of data at {PROCESSED_DATA_PATH}...")
    spark = SparkSession.builder.appName("SteamDataVerify").getOrCreate()

    try:
        # Read the Parquet file into a DataFrame
        df = spark.read.parquet(PROCESSED_DATA_PATH)

        print("--- Data Schema ---")
        df.printSchema()

        print("\n--- Sample Data (Top 10 Rows) ---")
        df.show(10)

        print(f"\nTotal rows in processed data: {df.count():,}")
        print("\nVerification complete!")

    except Exception as e:
        print(f"An error occurred during data verification: {e}")
        spark.stop()
        raise

    finally:
        spark.stop()

if __name__ == "__main__":
    verify_data()