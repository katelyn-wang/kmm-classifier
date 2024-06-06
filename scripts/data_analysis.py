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

def pretty_print(chunk):
    for row in chunk:
        print(row)

def plot_histogram(ax, title, x_label, y_label, data=[], bins=[]):
    # if bins == []:
    #     # Calculate the 90th percentile to ignore the right 10% of outliers
    #     max_value = np.percentile(data, 90)
    
    #     bins = np.linspace(min(data), max_value, num=30)  # You can adjust the number of bins as needed
    #     # bins = [x for x in range(int(min(data)), int(max(data)))]
    ax.hist(data, bins=bins, edgecolor='black')
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)

def calculate_bins(data1, data2):
    combined_data = np.concatenate([data1, data2])
    max_value = np.percentile(combined_data, 95)
    bins = np.linspace(min(combined_data), max_value, num=30)
    return bins

def main(options):

    all_gt_arrays = load_satellite_dir(options.raw_dir, [SatelliteType.GT])
    # print(len(all_gt_arrays))

    for electricity_threshold in range(12,16):
        for proportion_threshold in range(1,20):
            proportion_threshold /= 20

            # all_electricity_mean = []
            # all_no_electricity_mean = []

            # all_electricity_std = []
            # all_no_electricity_std = []

            # all_electricity_max = []
            # all_no_electricity_max = []

            electricity_pixels_over_thresh = []
            electricity_pixels_under_thresh = []
            no_electricity_pixels_over_thresh = []
            no_electricity_pixels_under_thresh = []

            # electricity_threshold = 11
            # proportion_threshold = 0.95

            electricity_has_more_bright_count = 0
            electricity_over_proportion_thresh_count = 0
            no_electricity_has_more_dim_count = 0
            no_electricity_under_proportion_thresh_count = 0


            total_electricity_chunk_count = 0
            electricity_bright_proportions = []
            total_no_electricity_chunk_count = 0
            no_electricity_bright_proportions = []

            for gt_arr in all_gt_arrays:
                gt_arr = gt_arr[0]
                gt_arr = gt_arr[0][0]
                raw_viirs_path = "data/raw/Train/"+gt_arr.attrs['parent_tile_id']
                raw_viirs_file = load_satellite(Path(raw_viirs_path), SatelliteType.VIIRS)
                max_projection_viirs_arr = maxprojection_viirs(raw_viirs_file).values[0][0]

                gt_dim_1, gt_dim_2 = gt_arr.shape
                electricity_chunk_metric_arr = []
                no_electricity_chunk_metric_arr = []

                for i in range(gt_dim_1):
                    for j in range(gt_dim_2):
                        gt_pixel = gt_arr[i][j]
                        start_i = 50*i
                        end_i = 50*(i+1)
                        start_j = 50*j
                        end_j = 50*(j+1)
                        max_viirs_chunk = max_projection_viirs_arr[start_i:end_i, start_j:end_j]
                        # chunk_max = np.max(max_viirs_chunk)
                        # std_deviation = np.std(max_viirs_chunk)
                        # mean_brightness = np.mean(max_viirs_chunk)
                        bright_count = (max_viirs_chunk >= electricity_threshold).sum()
                        dim_count = (max_viirs_chunk < electricity_threshold).sum()
                        bright_proportion = bright_count/(dim_count+bright_count)

                        # if the pixel contains a settlement with electricity
                        if gt_pixel == 3:
                            # electricity_chunk_metric_arr.append(round(std_deviation + math.log10(chunk_max), 3))
                            # all_electricity_mean.append(mean_brightness)
                            # all_electricity_std.append(std_deviation)
                            # all_electricity_max.append(chunk_max)
                            electricity_pixels_over_thresh.append(bright_count)
                            electricity_pixels_under_thresh.append(dim_count)
                            # other possible metrics
                                # check if bright_count > dim_count
                                # check bright_count/total_count against other threshold?
                            if bright_count > dim_count:
                                electricity_has_more_bright_count += 1
                                pass # is correctly classified?
                            if bright_proportion > proportion_threshold:
                                electricity_over_proportion_thresh_count += 1
                            total_electricity_chunk_count += 1
                            electricity_bright_proportions.append(bright_proportion)
                        
                        # # if the pixel contains a settlement without electricity
                        if gt_pixel == 1:
                            # no_electricity_chunk_metric_arr.append(round(std_deviation + math.log10(chunk_max), 3))
                            # all_no_electricity_mean.append(mean_brightness)
                            # all_no_electricity_std.append(std_deviation)
                            # all_no_electricity_max.append(chunk_max)
                            no_electricity_pixels_over_thresh.append(bright_count)
                            no_electricity_pixels_under_thresh.append(dim_count)
                            if bright_count < dim_count:
                                no_electricity_has_more_dim_count += 1
                                pass # is correctly classified?
                            if bright_proportion < proportion_threshold:
                                no_electricity_under_proportion_thresh_count += 1
                            total_no_electricity_chunk_count += 1
                            no_electricity_bright_proportions.append(bright_proportion)

                    
            # print(sorted(all_electricity_mean))

            # bins_mean = calculate_bins(all_no_electricity_mean, all_electricity_mean)
            # bins_std = calculate_bins(all_no_electricity_std, all_electricity_std)
            # bins_max = calculate_bins(all_no_electricity_max, all_electricity_max)
            # bins_raw = calculate_bins(all_no_electricity_pixels, all_electricity_pixels
            settlement_with_no_electricity_accuracy = no_electricity_under_proportion_thresh_count/total_no_electricity_chunk_count
            settlement_with_electricity_accuracy = electricity_over_proportion_thresh_count/total_electricity_chunk_count
            total_accurate_count = settlement_with_no_electricity_accuracy*total_no_electricity_chunk_count+settlement_with_electricity_accuracy*total_electricity_chunk_count
            totaL_accurate_proportion = total_accurate_count/(total_no_electricity_chunk_count+total_electricity_chunk_count)
            print()
            print('Brightness threshold:', electricity_threshold)
            print('Proportion threshold:', proportion_threshold)
            if totaL_accurate_proportion > 0.7:
                print()
                print('Settlements with electricity')
                # print('Total number of GT pixels labeled as this class:', total_electricity_chunk_count)
                total_over = sum(electricity_pixels_over_thresh)
                total_under = sum(electricity_pixels_under_thresh)
                # print('Total pixels over threshold:', total_over)
                # print('Total pixels under threshold:', total_under)
                # print('Proprotion of over:', total_over/(total_over+total_under))
                # print('Proportion of chunks with more bright than dim pixels', electricity_has_more_bright_count/total_electricity_chunk_count)
                # print('Avg proportion of bright pixels vs total pixels per chunk', np.mean(electricity_bright_proportions))
                print('Proportion of chunks with bright proportion over threshold:', settlement_with_electricity_accuracy)

                print()

                print('Settlements with no electricity')
                # print('Total number of GT pixels labeled as this class:', total_no_electricity_chunk_count)
                total_over = sum(no_electricity_pixels_over_thresh)
                total_under = sum(no_electricity_pixels_under_thresh)
                # print('Total pixels over threshold:', total_over)
                # print('Total pixels under threshold:', total_under)
                # print('Proportion of under:', total_under/(total_over+total_under))
                # print('Proportion of chunks with more dim than bright pixels', no_electricity_has_more_dim_count/total_no_electricity_chunk_count)
                # print('Avg proportion of bright pixels vs total pixels per chunk', np.mean(no_electricity_bright_proportions))
                print('Proportion of chunks with bright proportion under threshold:', settlement_with_no_electricity_accuracy)
                print()
                print('Total accuracy', totaL_accurate_proportion)
            else:
                print('bad set of parameters')

    # Mean
    # fig, axs = plt.subplots(nrows=3, ncols=2, figsize=(15, 10))
    # plot_histogram(axs[0, 0], "No Electricity", "Pixel Brightness Mean Range", "Frequency", all_no_electricity_mean, bins_mean)
    # plot_histogram(axs[0, 1], "Electricity", "Pixel Brightness Mean Range", "Frequency", all_electricity_mean, bins_mean)

    # Row 2
    # plot_histogram(axs[1, 0], "No Electricity", "Pixel Brightness Std Dev", "Frequency", all_no_electricity_std, bins_std)
    # plot_histogram(axs[1, 1], "Electricity", "Pixel Brightness Std Dev", "Frequency", all_electricity_std, bins_std)

    # Row 3
    # plot_histogram(axs[2, 0], "No Electricity", "Pixel Brightness Max", "Frequency", all_no_electricity_max, bins_max)
    # plot_histogram(axs[2, 1], "Electricity", "Pixel Brightness Max", "Frequency", all_electricity_max, bins_max)
    # plot_histogram(axs[2, 0], "No Electricity Bright Pixel Count", "Pixel Counts", "Frequency", all_no_electricity_pixels, bins_raw)
    # plot_histogram(axs[2, 1], "Electricity Bright Pixel Count", "Pixel Counts", "Frequency", all_electricity_pixels, bins_raw)

    # plt.tight_layout()
    # plt.show()
    
    # plot_data("Settlements with Electricity", "Pixel Brightness Mean Range", "Frequency", data=all_electricity_mean)

    # plot_data("Settlements with No Electricity", "Pixel Bright Mean Range", "Frequency", data=all_no_electricity_mean)
    
    # plot_data("Settlements with Electricity", "Pixel Brightness Std Dev", "Frequency", data=all_electricity_std)

    # plot_data("Settlements with No Electricity", "Pixel Brightness Std Dev", "Frequency", data=all_no_electricity_std)
    
    # plot_data("Settlements with Electricity", "Pixel Brightness Max", "Frequency", data=all_electricity_max)

    # plot_data("Settlements with No Electricity", "Pixel Brightness Max", "Frequency", data=all_no_electricity_max)



    # print(sorted(all_no_electricity_mean))
    #     # if False:       
    #     if len(electricity_chunk_metric_arr) > 0:
    #         # should we do like some math stuff so uhhh. like for example lets say the pixel looks like
    #         # we place like a higher emphasis on the 14 ? yk. bc i think averaging kind of loses the importance of the 14
    #         # should we log all the values first? or uhhh opposite of log... 
    #         # no i mean uhh each value inside a chunk (pixel)
    #         # bc i know that u use log to minimize the effect of a slightly higher number so theres like
    #         # some math concept of maximizing the effect i think.
            
    #         # [12, 12, 11]
    #         # [11, 12, 13]
    #         # [12, 13, 14]

    #         print(gt_arr.attrs['parent_tile_id'])
    #         # print('no electricity min max and max max', min(no_electricity_chunk_metric_arr), max(no_electricity_chunk_metric_arr))
    #         # print('no electricity', sorted(no_electricity_chunk_metric_arr))
    #         # print()
    #         # print('electricity', sorted(electricity_chunk_metric_arr))
    #         if np.mean(electricity_chunk_metric_arr) > np.mean(no_electricity_chunk_metric_arr):
    #             print('mean electricity value > meam no electricity value')

    #         # how print in like no like im printig the whole array rn do u see ^
    #         # oh. i see what you mean.
    #         # okay so. each value in the no electricity chunk max array corresponds to one gt_pixel?, has like a ground truth eacch
    #         # ahh okay i was just thinking uhhh we look at the whole chunk and its ground truth
    #         # bc its hard to analyze the data just
            
    #         # wait but these aren't chunks, they're the max value from each chunk
    #         # wait what are you trying to do lol
    #         # corresponds to the max pixel value for a given chunk that had a gt pixel value of 3
    #         # oh if you want the chunk then we can go upp a bit
    #         # print()
    #         # print('electricity min max and max max', min(electricity_chunk_metric_arr), max(electricity_chunk_metric_arr))
    #         # print(electricity_chunk_metric_arr)
    #         print()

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
