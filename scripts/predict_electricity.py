import sys
from argparse import ArgumentParser
from pathlib import Path

sys.path.append(".")
from src.esd_data.datamodule import ESDDataModule
from src.models.supervised.satellite_module import ESDSegmentation
from src.utilities import ESDConfig
from src.visualization.restitch_plot import restitch_and_plot, restitch_and_save_to_tiff
from src.preprocessing.file_utils import get_parent_tile_id
import tifffile as tiff
from src.preprocessing.file_utils import load_satellite
from src.utilities import SatelliteType
from src.preprocessing.preprocess_sat import maxprojection_viirs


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

    if False:

        # load model from checkpoint
        model = ESDSegmentation.load_from_checkpoint(options.model_path)
        # set model to eval mode
        model.eval()

        # get a list of all processed tiles
        # processed_tiles = list(options.processed_dir.rglob("Tile*"))
        processed_tiles = list(Path(options.processed_dir/"Train/subtiles").glob("Tile*"))
    
        # for each tile
        for tile in processed_tiles:
            # run restitch and plot
            restitch_and_save_to_tiff(
                options=options, datamodule=datamodule, model=model, parent_tile_id=get_parent_tile_id(tile), 
                results_dir=options.intermediate_tiffs_dir, accelerator=options.accelerator
            )

    # get a list of all predictions
    prediction_tiles = list(options.intermediate_tiffs_dir.glob("Tile*"))
    # print(prediction_tiles)
    electricity_threshold = 100
    pixels_per_chunk_to_be_electric = 10
    for tiff_file in prediction_tiles[0:2]:
        predicted_img = tiff.imread(tiff_file)

        curr_tile = get_parent_tile_id(tiff_file).split('.tif')[0]

        # get max_viirs projection file using curr_tile
        raw_viirs_path = "data/raw/Train/"+curr_tile
        raw_viirs_file = load_satellite(Path(raw_viirs_path), SatelliteType.VIIRS)
        max_projection_viirs_arr = maxprojection_viirs(raw_viirs_file).values[0][0]

        # print(predicted_img.shape, max_projection_viirs_arr.shape)
        predict_dim_1, predict_dim_2 = predicted_img.shape
        tile_min, tile_max = 0, 0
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
                    bright_count = (max_viirs_chunk > electricity_threshold).sum()
                    if bright_count < pixels_per_chunk_to_be_electric:
                        print('this settlement needs electricity!!')
                    # print(f'this settlement has {bright_count} pixels that have electricity')

                # (0, 0) should become (0, 0) to (15, 15)
                # (0, 1) should become ()
                # print(f'prediction_pixel {i}, {j}', prediction_pixel)
                # print(f'max_viirs_chunk from {start_i}, {end_i} to {start_j}, {end_j}')
                tile_min, tile_max = min(tile_min, min(max_viirs_chunk.flatten())), max(tile_max, max(max_viirs_chunk.flatten()))
                # print("chunk is")
                # for viirs_i in range(start_i, end_i):
                #     for viirs_j in range(start_j, end_j):
                #         print(max_projection_viirs_arr[viirs_i][viirs_j], end=None)
                # grab max_projection_viirs[i:15*i][j:15*j]
        print(f'tile_min and tile_max for {curr_tile}:', tile_min, tile_max)

        # for each pixel
            # compare value in predicted_img to viirs_projection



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
