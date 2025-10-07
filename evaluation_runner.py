
import pandas as pd
import argparse
from evaluation import run_evaluation

from logger import get_logger

logger = get_logger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Run evaluation on a validation dataset.")
    parser.add_argument("validation_file", type=str, help="Path to the validation CSV file.")
    args = parser.parse_args()

    try:
        validation_df = pd.read_csv(args.validation_file)
        metrics = run_evaluation(validation_df)
        logger.info(metrics)
    except FileNotFoundError:
        logger.error(f"Error: The file {args.validation_file} was not found.")
    except ValueError as e:
        logger.error(f"Error: {e}")

if __name__ == "__main__":
    main()
