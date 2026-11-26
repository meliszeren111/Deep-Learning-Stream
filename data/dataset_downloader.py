from pathlib import Path
import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo
# import tensorflow_datasets as tfds
# from torchvision import datasets
# from keras import datasets
from sklearn import datasets
import kaggle
from sklearn.datasets import fetch_openml
from datasets import load_dataset
OUT = Path("downloaded_datasets")


def get_dataset(source: str, dataset_id: str, **kwargs):
    folder = OUT / source / dataset_id.replace("/", "_")
    folder.mkdir(parents=True, exist_ok=True)

    if source == "huggingface":
        ds = load_dataset(dataset_id, **kwargs)
        ds.save_to_disk(str(folder))

    # elif source == "tfds":
    #     tfds.load(dataset_id, data_dir=str(folder), **kwargs)
    #
    # elif source == "torchvision":
    #     cls = getattr(datasets, dataset_id)
    #     cls(root=str(folder), download=True, **kwargs)
    #
    # elif source == "keras":
    #     mod = getattr(datasets, dataset_id)
    #     (x_train, y_train), (x_test, y_test) = mod.load_data(**kwargs)
    #     np.savez(folder / "data.npz", x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)

    elif source == "sklearn":
        fn = getattr(datasets, f"load_{dataset_id}", None) or getattr(datasets, f"fetch_{dataset_id}")
        b = fn(**kwargs)
        if hasattr(b, "data") and b.data is not None:
            df = pd.DataFrame(b.data)
            if hasattr(b, "target") and b.target is not None:
                df["target"] = b.target
            df.to_csv(folder / "dataset.csv", index=False)

    elif source == "openml":
        key = {"data_id": int(dataset_id)} if dataset_id.isdigit() else {"name": dataset_id}
        df, y = fetch_openml(**key, as_frame=True, return_X_y=True, **kwargs)
        if y is not None:
            df["target"] = y
        df.to_csv(folder / "dataset.csv", index=False)

    elif source == "kaggle":
        kaggle.api.dataset_download_files(dataset_id, path=str(folder), unzip=True, **kwargs)

    elif source == "uci":
        ds = fetch_ucirepo(id=int(dataset_id))
        if ds.data.features is not None:
            ds.data.features.to_csv(folder / "features.csv", index=False)
        if ds.data.targets is not None:
            ds.data.targets.to_csv(folder / "targets.csv", index=False)

    else:
        raise ValueError(f"Bilinmeyen kaynak: {source}")

    print(f"Kaydedildi -> {folder}")
    return folder


get_dataset("huggingface", "imdb")
get_dataset("huggingface", "glue", name="mrpc")
get_dataset("tfds", "mnist", split="train")
get_dataset("torchvision", "CIFAR10", train=True)
get_dataset("keras", "mnist")
get_dataset("sklearn", "iris")
get_dataset("sklearn", "california_housing")
get_dataset("openml", "61")
get_dataset("kaggle", "zynicide/wine-reviews")
get_dataset("uci", "53")