import argparse
from .modeling import train_from_csv

def main():
    parser = argparse.ArgumentParser(description="Train leakage-safe energy models.")
    parser.add_argument("--data", required=True, help="Path to energy CSV file")
    parser.add_argument("--output", default="artifacts")
    args = parser.parse_args()
    print(train_from_csv(args.data, args.output).to_string(index=False))

if __name__ == "__main__":
    main()
