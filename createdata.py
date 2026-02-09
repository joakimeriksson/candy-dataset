# Python function to automatically create data.yaml config file
# 1. Reads "classes.txt" file to get list of class names
# 2. Creates data dictionary with correct paths to folders, number of classes, and names of classes
# 3. Writes data in YAML format to data.yaml
import yaml
import os
import argparse

def create_data_yaml(path_to_classes_txt, path_to_data_yaml, path_to_data):
    # Read classes.txt to get class names
    if not os.path.exists(path_to_classes_txt):
        print(f'classes.txt file not found at {path_to_classes_txt}!')
        return

    with open(path_to_classes_txt, 'r') as f:
        classes = [line.strip() for line in f if line.strip()]

    number_of_classes = len(classes)

    # Create data dictionary
    data = {
        'path': os.path.abspath(path_to_data),
        'train': 'train/images',
        'val': 'validation/images',
        'nc': number_of_classes,
        'names': classes
    }

    # Write data to YAML file
    with open(path_to_data_yaml, 'w') as f:
        yaml.dump(data, f, sort_keys=False)
    print(f'Created config file at {path_to_data_yaml}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Create data.yaml config file for YOLO training.')
    parser.add_argument('classes', help='Path to classes.txt file')
    parser.add_argument('output', help='Path to output data.yaml file')
    parser.add_argument('data', help='Path to dataset catalog')
    args = parser.parse_args()

    create_data_yaml(args.classes, args.output, args.data)
