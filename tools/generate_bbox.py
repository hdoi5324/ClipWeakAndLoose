import argparse

def main():
    # Create the parser
    parser = argparse.ArgumentParser(description="Describe what your script does here.")

    # Add arguments
    parser.add_argument("--dataset_dir", default="./datasets/", help="Path to the input file")
    parser.add_argument("--output_dir", default="./outputs/", help="Path to the output file")
    parser.add_argument("--annotation_id", help="Squidle annotation id")

    # Parse the arguments
    args = parser.parse_args()

    # Access the arguments
    if args.verbose:
        print(f"Reading from {args.input}")
        print(f"Writing to {args.output}")

    # Your main logic here
    with open(args.input, 'r') as infile:
        data = infile.read()

    with open(args.output, 'w') as outfile:
        outfile.write(data)

if __name__ == "__main__":
    main()
