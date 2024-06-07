import sys
from argparse import ArgumentParser
from pathlib import Path

sys.path.append(".")
from src.esd_data.datamodule import ESDDataModule
from src.models.supervised.satellite_module import ESDSegmentation
from src.utilities import ESDConfig
from src.visualization.restitch_plot import restitch_and_plot, restitch_and_save_to_tiff, restitch_and_plot_randforest
from src.preprocessing.file_utils import get_parent_tile_id
import tifffile as tiff
import numpy as np
from src.preprocessing.file_utils import load_satellite
from src.utilities import SatelliteType
from src.preprocessing.preprocess_sat import maxprojection_viirs
from src.models.supervised.random_forest_module import RandomForest

ROOT = Path.cwd()

def evaluate_final_tiffs(options):
    accuracies = []
    true_positives = []
    false_positives = []
    false_negatives = []
    
    final_tiles = list(options.final_tiffs_dir.glob("Tile*"))
    print(len(final_tiles))
    for final_tile_path in final_tiles:
        curr_tile = str(final_tile_path).split('/')[-1].split('_')[0]
        curr_ground_truth_path = f"data/raw/Train/{curr_tile}/groundTruth.tif"
        gt_img = tiff.imread(curr_ground_truth_path) - 1
        final_img = tiff.imread(final_tile_path)
        # print('original')
        # print(gt_img)
        # print('final')
        # print(final_img)

        total_count = 0
        total_positives = 0
        total_negatives = 0
        correct_count = 0
        true_positive_count = 0
        false_positive_count = 0
        false_negative_count = 0

        img_dim_1, img_dim_2 = gt_img.shape
        for i in range(img_dim_1):
            for j in range(img_dim_2):
                if final_img[i][j] == 1:
                    if gt_img[i][j] == 1:
                        true_positive_count += 1
                        correct_count += 1
                        total_positives += 1
                        # print(total_positives)
                    else:
                        false_positive_count += 1
                        total_negatives += 1
                        pass # is wrong
                else:
                    if gt_img[i][j] == 1:
                        false_negative_count += 1
                        total_positives += 1
                        # print(total_positives)
                        pass # is wrong
                    else:
                        correct_count += 1
                        total_negatives += 1
                total_count += 1
        print(f'Accuracy for {curr_tile}:', round(correct_count/total_count, 3))
        accuracies.append(correct_count/total_count)
        # print(total_positives, total_negatives)
        if total_positives != 0:
            true_positives.append(true_positive_count/total_positives)
            false_negatives.append(false_negative_count/total_positives)
        if total_negatives != 0:
            false_positives.append(false_positive_count/total_negatives)

    print('Average accuracy', np.mean(accuracies))
    print('Average true positive', round(np.mean(true_positives), 3))
    print('Average false positive', round(np.mean(false_positives), 3))
    print('Average false negatives', round(np.mean(false_negatives), 3))

def main(options):
    # initialize datamodule
    datamodule = ESDDataModule(
        processed_dir=options.processed_dir,
        raw_dir=options.raw_dir,
        batch_size=options.batch_size,
        seed=options.seed,
        selected_bands=options.selected_bands,
        slice_size=options.slice_size
    )
    # prepare data
    datamodule.prepare_data()
    datamodule.setup("fit")

    # load model from checkpoint
    if options.model_type == "RandomForestClassifier":
        model = RandomForest.load_from_checkpoint(options.model_path)
        model.load_model(ROOT / "models" / options.model_type / "random_forest_model.pkl")
    else:
        model = ESDSegmentation.load_from_checkpoint(options.model_path)
    # set model to eval mode
    model.eval()

    # get a list of all processed tiles
    # processed_tiles = list(options.processed_dir.rglob("Tile*"))
    processed_tiles = list(Path(options.processed_dir/"Train/subtiles").glob("Tile*"))

    if not (ROOT / "data" / "intermediate_tiffs" / options.model_type).exists():
        # for each tile
        for tile in processed_tiles:
            # run restitch and plot
            restitch_and_save_to_tiff(
                options=options, datamodule=datamodule, model=model, parent_tile_id=get_parent_tile_id(tile), 
                results_dir=options.intermediate_tiffs_dir, accelerator=options.accelerator
            )

        print('finished restitch and save to tiff')
    else:
        print('already have tiff files')

    # get a list of all predictions
    prediction_tiles = list(options.intermediate_tiffs_dir.glob("Tile*"))

    pixel_brightness_threshold = 14
    brightness_percentage_threshold = 0.2
    # pixels_per_chunk_to_be_electric = 10

    for tiff_file in prediction_tiles:
        predicted_img = tiff.imread(tiff_file)

        curr_tile = get_parent_tile_id(tiff_file).split('.tif')[0]

        # get max_viirs projection file using curr_tile
        raw_viirs_path = "data/raw/Train/"+curr_tile
        raw_viirs_file = load_satellite(Path(raw_viirs_path), SatelliteType.VIIRS)
        max_projection_viirs_arr = maxprojection_viirs(raw_viirs_file).values[0][0]

        # print(predicted_img.shape, max_projection_viirs_arr.shape)
        predict_dim_1, predict_dim_2 = predicted_img.shape
        # tile_min, tile_max = 0, 0
        for i in range(predict_dim_1):
            for j in range(predict_dim_2):
                prediction_pixel = predicted_img[i][j] # 0 or 1
                start_i = 50*i
                end_i = 50*(i+1)
                start_j = 50*j
                end_j = 50*(j+1)
                max_viirs_chunk = max_projection_viirs_arr[start_i:end_i, start_j:end_j]

                # if model predicted that a settlement exists for the current chunk
                if prediction_pixel == 1:

                    num_bright_pixels = (max_viirs_chunk >= pixel_brightness_threshold).sum()
                    num_dim_pixels = (max_viirs_chunk < pixel_brightness_threshold).sum()
                    bright_pixel_percentage = num_bright_pixels/(num_dim_pixels+num_bright_pixels)
                    
                    if bright_pixel_percentage < brightness_percentage_threshold:
                        predicted_img[i][j] = 1
                    else:
                        predicted_img[i][j] = 0
                else:
                    predicted_img[i][j] = 0

        # predicted_img has finished processing
        Path(options.final_tiffs_dir.parent).mkdir(exist_ok=True)
        Path(options.final_tiffs_dir).mkdir(exist_ok=True)
        # print(curr_tile)
        tiff.imwrite(options.final_tiffs_dir / f"{curr_tile}_final.tif", predicted_img)
    
        # visualize final_tiffs
        # print(predicted_img)
    
    evaluate_final_tiffs(options)



if __name__ == "__main__":
    config = ESDConfig()
    parser = ArgumentParser()

    parser.add_argument(
        "--model_path", type=str, help="Model path.", default=config.model_path
    )
    parser.add_argument(
        "--raw_dir", type=str, default=config.raw_dir, help="Path to raw directory"
    )
    parser.add_argument(
        "-p", "--processed_dir", type=str, default=config.processed_dir, help="."
    )
    parser.add_argument(
        "--results_dir", type=str, default=config.intermediate_tiffs_dir, help="Results dir"
    )
    main(ESDConfig(**parser.parse_args().__dict__))
