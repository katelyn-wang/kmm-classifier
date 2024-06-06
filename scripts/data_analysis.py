import sys
from argparse import ArgumentParser
from pathlib import Path
import math
import matplotlib.pyplot as plt

sys.path.append(".")
from src.esd_data.datamodule import ESDDataModule
from src.models.supervised.satellite_module import ESDSegmentation
from src.utilities import ESDConfig
from src.visualization.restitch_plot import restitch_and_plot, restitch_and_save_to_tiff
from src.preprocessing.file_utils import get_parent_tile_id, load_satellite_dir
import tifffile as tiff
from src.preprocessing.file_utils import load_satellite
from src.utilities import SatelliteType
from src.preprocessing.preprocess_sat import maxprojection_viirs
import numpy as np

HAS_ELECTRICITY = 3
HAS_NO_ELECTRICITY = 1

def print_chunk(chunk):
    for row in chunk:
        print(row)

def plot_histogram(ax, title, x_label, y_label, data=[], bins=[]):
    # bins = [x for x in range(int(min(data)), int(max(data)))] # for calculating bins w/o ignoring outliers
    ax.hist(data, bins=bins, edgecolor='black')
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)

def calculate_bins(data1, data2):
    combined_data = np.concatenate([data1, data2])
    max_value = np.percentile(combined_data, 98) # ignore right end 2% of outliers
    bins = np.linspace(min(combined_data), max_value, num=30)
    return bins

def plot_data_analysis(options):
    all_gt_arrays = load_satellite_dir(options.raw_dir, [SatelliteType.GT])
    downsampling_size = np.prod([int(x) for x in options.pool_sizes.split(",")])
    
    electricity_data = {"mean": [], "std": [], "max": []}
    no_electricity_data = {"mean": [], "std": [], "max": []}

    for gt_arr in all_gt_arrays:
        gt_arr = gt_arr[0][0][0]

        raw_viirs_path = "data/raw/Train/"+gt_arr.attrs['parent_tile_id']
        raw_viirs_file = load_satellite(Path(raw_viirs_path), SatelliteType.VIIRS)
        max_projection_viirs_arr = maxprojection_viirs(raw_viirs_file).values[0][0]

        gt_dim_1, gt_dim_2 = gt_arr.shape

        for i in range(gt_dim_1):
            for j in range(gt_dim_2):
                chunk_gt = gt_arr[i][j]

                start_i = downsampling_size*i
                end_i = downsampling_size*(i+1)
                start_j = downsampling_size*j
                end_j = downsampling_size*(j+1)

                max_viirs_chunk = max_projection_viirs_arr[start_i:end_i, start_j:end_j]

                mean_brightness = np.mean(max_viirs_chunk)
                std_deviation = np.std(max_viirs_chunk)
                brightness_max = np.max(max_viirs_chunk)

                if chunk_gt == HAS_NO_ELECTRICITY:
                    no_electricity_data['mean'].append(mean_brightness)
                    no_electricity_data['std'].append(std_deviation)
                    no_electricity_data['max'].append(brightness_max)
                elif chunk_gt == HAS_ELECTRICITY:
                    electricity_data['mean'].append(mean_brightness)
                    electricity_data['std'].append(std_deviation)
                    electricity_data['max'].append(brightness_max)
    
    bins_mean = calculate_bins(no_electricity_data['mean'], electricity_data['mean'])
    bins_std = calculate_bins(no_electricity_data['std'], electricity_data['std'])
    bins_max = calculate_bins(no_electricity_data['max'], electricity_data['max'])

    # Mean
    fig, axs = plt.subplots(nrows=3, ncols=2, figsize=(15, 10))
    plot_histogram(axs[0, 0], "No Electricity", "Pixel Brightness Mean", "Frequency", no_electricity_data['mean'], bins_mean)
    plot_histogram(axs[0, 1], "Electricity", "Pixel Brightness Mean", "Frequency", electricity_data['mean'], bins_mean)

    # Standard Deviation
    plot_histogram(axs[1, 0], "No Electricity", "Pixel Brightness Standard Deviation", "Frequency", no_electricity_data['std'], bins_std)
    plot_histogram(axs[1, 1], "Electricity", "Pixel Brightness Standard Deviation", "Frequency", electricity_data['std'], bins_std)

    # Brightest Pixel
    plot_histogram(axs[2, 0], "No Electricity", "Pixel Brightness Max", "Frequency", no_electricity_data['max'], bins_max)
    plot_histogram(axs[2, 1], "Electricity", "Pixel Brightness Max", "Frequency", electricity_data['max'], bins_max)

    plt.tight_layout()
    plt.show()

def main(options):
    # selecting threshold algorithm

    all_gt_arrays = load_satellite_dir(options.raw_dir, [SatelliteType.GT])
    downsampling_size = np.prod([int(x) for x in options.pool_sizes.split(",")])

    for pixel_brightness_threshold in range(12,16):
        for brightness_percentage_threshold in range(1,20):
            brightness_percentage_threshold /= 20

            # Note:
            # settlement with electricity chunks are very capable of having dim pixels
            # although settlement without electricity chunks are much less capable of having bright pixels

            # 50x50 pixels in a chunk
            # 16x16 chunks in a tile

            electricity_data = {
                "classified_correctly": [], # so far not using classified correctly/incorrectly (can store/use data later if needed)
                "classified_incorrectly": [], 
                "num_bright_pixels": [], 
                "num_dim_pixels": [], 
                "bright_pixel_percentage": []
            }
            no_electricity_data = {
                "classified_correctly": [],
                "classified_incorrectly": [], 
                "num_bright_pixels": [], 
                "num_dim_pixels": [], 
                "bright_pixel_percentage": []
            }

            num_classified_correctly_electricity = 0
            num_classified_correctly_no_electricity = 0

            for gt_arr in all_gt_arrays:
                gt_arr = gt_arr[0][0][0]

                raw_viirs_path = "data/raw/Train/"+gt_arr.attrs['parent_tile_id']
                raw_viirs_file = load_satellite(Path(raw_viirs_path), SatelliteType.VIIRS)
                max_projection_viirs_arr = maxprojection_viirs(raw_viirs_file).values[0][0]

                gt_dim_1, gt_dim_2 = gt_arr.shape

                for i in range(gt_dim_1):
                    for j in range(gt_dim_2):
                        chunk_gt = gt_arr[i][j]
                        
                        start_i = downsampling_size*i
                        end_i = downsampling_size*(i+1)
                        start_j = downsampling_size*j
                        end_j = downsampling_size*(j+1)

                        max_viirs_chunk = max_projection_viirs_arr[start_i:end_i, start_j:end_j]
                        
                        num_bright_pixels = (max_viirs_chunk >= pixel_brightness_threshold).sum()
                        num_dim_pixels = (max_viirs_chunk < pixel_brightness_threshold).sum()
                        bright_pixel_percentage = num_bright_pixels/(num_dim_pixels+num_bright_pixels)

                        if chunk_gt == HAS_NO_ELECTRICITY:
                            no_electricity_data["num_bright_pixels"].append(num_bright_pixels)
                            no_electricity_data["num_dim_pixels"].append(num_dim_pixels)
                            no_electricity_data["bright_pixel_percentage"].append(bright_pixel_percentage)
                        elif chunk_gt == HAS_ELECTRICITY:
                            electricity_data["num_bright_pixels"].append(num_bright_pixels)
                            electricity_data["num_dim_pixels"].append(num_dim_pixels)
                            electricity_data["bright_pixel_percentage"].append(bright_pixel_percentage)

            electricity_data["bright_pixel_percentage"] = np.array(electricity_data["bright_pixel_percentage"])
            no_electricity_data["bright_pixel_percentage"] = np.array(no_electricity_data["bright_pixel_percentage"])

            no_electricity_data["num_chunks"] = (no_electricity_data["bright_pixel_percentage"]).size
            electricity_data["num_chunks"] = (electricity_data["bright_pixel_percentage"]).size

            no_electricity_data["total_num_bright_pixels"] = sum(no_electricity_data["num_bright_pixels"])
            electricity_data["total_num_bright_pixels"] = sum(electricity_data["num_bright_pixels"])

            no_electricity_data["total_num_dim_pixels"] = sum(no_electricity_data["num_dim_pixels"])
            electricity_data["total_num_dim_pixels"] = sum(electricity_data["num_dim_pixels"])
            
            no_electricity_majority_dim = (no_electricity_data["bright_pixel_percentage"] < 0.5).sum()
            electricity_majority_bright = (electricity_data["bright_pixel_percentage"] >= 0.5).sum()

            num_classified_correctly_no_electricity = (no_electricity_data["bright_pixel_percentage"] < brightness_percentage_threshold).sum()
            num_classified_correctly_electricity = (electricity_data["bright_pixel_percentage"] >= brightness_percentage_threshold).sum()

            accuracy_no_electricity = num_classified_correctly_no_electricity/no_electricity_data["num_chunks"]
            accuracy_electricity = num_classified_correctly_electricity/electricity_data["num_chunks"]

            total_accurate_count = accuracy_no_electricity*no_electricity_data["num_chunks"]+accuracy_electricity*electricity_data["num_chunks"]
            total_accurate_proportion = total_accurate_count/(no_electricity_data["num_chunks"]+electricity_data["num_chunks"])

            print()
            print('Pixel brightness threshold:', pixel_brightness_threshold)
            print('Brightness percentage threshold:', brightness_percentage_threshold)
            if total_accurate_proportion > 0.7:
                print()
                print('Settlements with electricity')
                # print('Total number of GT pixels labeled as this class:', num_chunks_electricity)
                # print('Total number of bright pixels:', total_num_bright_pixels)
                # print('Total number of dim pixels:', total_num_dim_pixels)
                # print('Proprotion of over:', total_over/(total_over+total_under))
                # print('Proportion of chunks with more bright than dim pixels', electricity_majority_bright/total_electricity_chunk_count)
                # print('Avg proportion of bright pixels vs total pixels per chunk', np.mean(electricity_bright_proportions))
                print('Accuracy using threshold:', accuracy_electricity)
                print('Accuracy using majority:', electricity_majority_bright)

                print()

                print('Settlements with no electricity')
                # print('Total number of GT pixels labeled as this class:', num_chunks_no_electricity)
                # print('Total number of bright pixels:', total_num_bright_pixels)
                # print('Total number of dim pixels:', total_num_dim_pixels)
                # print('Proportion of under:', total_under/(total_over+total_under))
                # print('Proportion of chunks with more dim than bright pixels', no_electricity_has_more_dim_count/num_no_electricity_chunks)
                # print('Avg proportion of bright pixels vs total pixels per chunk', np.mean(no_electricity_bright_proportions))
                print('Accuracy using threshold:', accuracy_no_electricity)
                print('Accuracy using majority:', no_electricity_majority_dim)
                print()
                print('Total accuracy', total_accurate_proportion)
            else:
                print('bad set of parameters')

    # bins_raw = calculate_bins(all_no_electricity_pixels, all_electricity_pixels
    # plot_histogram(axs[2, 0], "No Electricity Bright Pixel Count", "Pixel Counts", "Frequency", all_no_electricity_pixels, bins_raw)
    # plot_histogram(axs[2, 1], "Electricity Bright Pixel Count", "Pixel Counts", "Frequency", all_electricity_pixels, bins_raw)

    # #             # if model predicted that a settlement exists for the current chunk
    # #             if prediction_pixel == 1:
    # #                 bright_count = (max_viirs_chunk > electricity_threshold).sum()
    # #                 if bright_count < pixels_per_chunk_to_be_electric:
    # #                     print('this settlement needs electricity!!')
    # #                 # print(f'this settlement has {bright_count} pixels that have electricity')

    # #             tile_min, tile_max = min(tile_min, min(max_viirs_chunk.flatten())), max(tile_max, max(max_viirs_chunk.flatten()))
    # #     print(f'tile_min and tile_max for {curr_tile}:', tile_min, tile_max)

    # # eval function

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
