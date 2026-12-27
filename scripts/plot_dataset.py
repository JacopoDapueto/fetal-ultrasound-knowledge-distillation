"""Number of images and of patients of each class, and distribution of the classes in the sets."""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def autolabel(rects, unit):
    """Attach a text label above each bar in *rects*, displaying its height."""
    for rect in rects:
        height = rect.get_height()
        plt.annotate('{0:2.2f}'.format(float(height)) + unit,
                     xy=(rect.get_x() + rect.get_width() / 2, height),
                     xytext=(0, 3),  # 3 points vertical offset
                     textcoords="offset points",
                     ha='center', va='bottom')


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-folder", default="Dataset")
    parser.add_argument("--csv-name", default="FETAL_PLANES_DB_data.csv")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    data = pd.read_csv(os.path.join(args.dataset_folder, args.csv_name))
    data.columns = data.columns.str.strip()

    print(data.groupby("Plane").agg(patients=("Patient_num", "nunique"),
                                    images=("Image_name", "count")))

    # same split of fetal_kd.data.Dataset
    train_data = data[data["Train"] == 1]
    train_size = int(0.9 * len(train_data))
    sets = [("train", 'b', train_data[:train_size]), ("test", 'g', data[data["Train"] == 0]),
            ("validation", 'r', train_data[train_size:])]

    labels = np.unique(data["Plane"])
    bar_width = 0.55
    index = np.arange(len(labels))

    plt.figure(figsize=(15, 10))
    for i, (name, color, d) in enumerate(sets):
        size = [100 * np.mean(d["Plane"] == label) for label in labels]
        bars = plt.bar(2*index + (i - 1) * bar_width, size,
                       bar_width, alpha=0.8, color=color, label=name)
        autolabel(bars, '%')

    plt.xlabel('Class')
    plt.ylabel('Size (%)')
    plt.title('Distribution of the datasets')
    plt.xticks(2*index, labels)
    plt.legend()
    plt.tight_layout()

    os.makedirs(args.output_dir, exist_ok=True)
    plt.savefig(os.path.join(args.output_dir, "dataset.png"))
