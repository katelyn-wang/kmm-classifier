from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import List, Union

import xarray as xr


# given
class SatelliteType(Enum):
    VIIRS_MAX_PROJ = "viirs_max_projection"
    VIIRS = "viirs"
    S1 = "sentinel1"
    S2 = "sentinel2"
    LANDSAT = "landsat"
    GT = "gt"
    GT_COMBINED = "gt_combined"


ROOT = Path.cwd()
PROJ_NAME = "CS175-spring-2024"
MODEL = "RandomForestClassifier"  # default, valid values are ["UNet", "SegmentationCNN", "FCNResnetTransfer"] # fmt: skip

@dataclass
class ESDConfig:
    processed_dir: Path = ROOT / "data" / "processed"
    raw_dir: Path = ROOT / "data" / "raw" / "Train"
    results_dir: Path = ROOT / "data" / "predictions" / MODEL
    intermediate_tiffs_dir: Path = ROOT / "data" / "intermediate_tiffs" / MODEL
    final_tiffs_dir: Path = ROOT / "data" / "final_tiffs" / MODEL
    viirs_dir: Path = ROOT / "data" / "processed" / "Train" / "subtiles"
    selected_bands = {
        SatelliteType.VIIRS: ["0"],
        SatelliteType.S1: ["VV", "VH"],
        SatelliteType.S2: [
            "12",
            "11",
            "09",
            "8A",
            "08",
            "07",
            "06",
            "05",
            "04",
            "03",
            "02",
            "01",
        ],
        SatelliteType.LANDSAT: [
            "11",
            "10",
            "9",
            "8",
            "7",
            "6",
            "5",
            "4",
            "3",
            "2",
            "1",
        ],
        SatelliteType.VIIRS_MAX_PROJ: ["0"],
    }

    accelerator: str = "cpu"
    batch_size: int = 2
    depth: int = 2
    devices: int = 1
    embedding_size: int = 64
    in_channels: int = 99  # num_dates * num_bands
    kernel_size: int = 3
    learning_rate: float = 0.002
    max_epochs: int = 1
    model_path: Path = ROOT / "models" / MODEL / "last.ckpt"
    model_type: str = MODEL
    n_encoders: int = 4
    num_workers: int = 8
    out_channels: int = 4  # 4 out channels for our 4 classes
    pool_sizes: str = "5,5,2"
    seed: int = 12378921
    slice_size: tuple = (2, 2)
    wandb_run_name: Union[str, None] = None

    # random forest classifier parameters
    bootstrap: bool = True
    criterion: str = "gini"     # gini, entropy, or log_loss
    fit_frequency: int = 25     # for how often random forest is fit (number of steps)
    max_depth: Union[int, None] = None
    max_features: Union[str, int, None] = None     # can be 'auto', 'sqrt', 'log2' an int or None
    min_samples_leaf: int = 1
    min_samples_split: int = 2
    n_estimators: int = 100


# given
def get_satellite_dataset_size(
    data_set: xr.Dataset, dims: List[str] = ["date", "band", "height", "width"]
):
    """
    Gets the shape of a dataset

    Parameters
    ----------
    data_set : xr.Dataset
        A satellite dataset
    dims: List[str]
        A list of dimensions of the data_set data_arrays
    Returns
    -------
    Tuple:
        Shape of the data_set, default is (date, band, height, width)
    """
    return tuple(data_set.sizes[d] for d in dims)
