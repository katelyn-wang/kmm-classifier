[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-24ddc0f5d75046c5622901739e7c5dd533143b0c8e959d652212380cedb1ea36.svg)](https://classroom.github.com/a/6ndC2138)
# kMM Classifier Final Project
### Team Members
- **K**atelyn Wang ([@katelyn-wang](https://github.com/katelyn-wang))
- **M**ichael Pien ([@ThatMegamind](https://github.com/ThatMegamind))
- **M**aithy Le ([@maithyy](https://github.com/maithyy))

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![PyTorch Lightning](https://img.shields.io/badge/PyTorch_Lightning-7D00FF?style=for-the-badge&logo=PyTorch_Lightning&logoColor=white)
![NumPy](https://img.shields.io/badge/numpy-%23013243.svg?style=for-the-badge&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-%23ffffff.svg?style=for-the-badge&logo=Matplotlib&logoColor=black)
![Xarray](https://img.shields.io/badge/Xarray-48B9C7?style=for-the-badge&logo=Xarray&logoColor=white)
![Weights and Biases](https://img.shields.io/badge/Weights_and_Biases-F9DC3e?style=for-the-badge&logo=Weights_and_Biases&logoColor=black)
![scikit-learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)

## Our Task
1. Use binary segmentation to identify **settlements** and **non-settlements** with a random forest classifier
  
2. Classify settlements as having **electricity** or **no electricity** using VIIRS nighttime data

## Overview of Project Architecture

The architecture of our project can be split into 3 distinct phases: preprocessing, settlement detection, and electricity detection. In our preprocessing step, we run a series of functions which extract, cleanup, and prepare the original satellite images to be fed into our machine learning models. In the settlement detection phase, we can run one of four models (Random Forest Classifier as our primary model, or Segmentation CNN, Trasnfer Resnet101, or U-Net as baseline models) to produce a classification of the pixels in each tile as either a settlement or no settlement. Finally, in the electricity detection phase, we run an algorithm which compares the predictions created by the machine learning model to max VIIRS projection data to determine whether each predicted settlement has electricity or not, producing a final output which labels each pixel as either having a settlement with no electricity, or anything else.


## Pipeline

![CS 175 Final Pipeline (4)](https://github.com/cs175cv-s2024/final-project-kmm-classifier/assets/92563733/f80e1dd7-0d9b-4ba8-ad0e-4d57c708b6b8)

## Segemntation Sample/Result

<img width="674" alt="Screenshot 2024-06-12 at 12 32 03 AM" src="https://github.com/cs175cv-s2024/final-project-kmm-classifier/assets/92563733/d720c395-9a04-43b9-8ea3-08dfeef2e39d">



## Installation + Getting Started

To begin, start by cloning this repository by running

```
git clone https://github.com/cs175cv-s2024/final-project-kmm-classifier.git
```

Then, navigate to the project folder and run the following command to install the necessary libraries and packages

```
pip install -r requirements.txt
```

This will successfuly set up the repository for use. Next, download the necessary data from this [link](https://drive.google.com/file/d/1mVDV9NkmyfZbkSiD5lkskv_MwOuYxiog/view), and place the Train data into a directory titled `data/raw`. To prepare the data for the binary segmentation task, make sure to run `extra_utils.py` before anything else.

Now, you can train any of the models provided by setting flags in the command to run the program. Notably, you can set the model of Random Forest Classifier by setting the flag `--model_type: RandomForestClassifier`. With the model_type flag plus any additional desired parameters, run `python3 scripts/train.py`. This should produce a `.ckpt` file under the models directory. You can then run `python3 scripts/predict_electricity.py` to produce a final prediction based on the output of the trained model, indicating what areas are likely to have settlements without electricity.

## Citing kMM Classifier
If you use kMM Classifier's work in your research, please use the following BibTeX entry.

```
@article{wang_le_pien_2024_settlement_detection,
  title={kMM Classifier Settlement and Electricity Detection},
  author={Wang, Katelyn and Le, Maithy and Pien, Michael},
  year={2024}
}
```

## How We Assembled Our Architecture
#### Random Forest Classifier
- [ ] Create a new file called `random_forest_model.py` inside `models/supervised`, which contains our PyTorch implementation of random forest model
  - Will be used for classifying settlement/no settlement
- [ ] Modify `satellite_module.py` to account for new type of model
- [ ] Modify `utilities.py` to account for new hyperparameters

#### Data Preprocessing
- [ ] For each ground truth image, create a new ground truth image, where 1 color is for settlements with electricity + settlements w/o electricity, and another color is the other two classes
  - Merge classes 1 and 3
  - Merge classes 2 and 4
- [ ] For each ground truth image, create a 2nd ground truth image, where 1 color is for electricity and another is for no electricity

#### Electricity Classification
- [ ] Write an algorithm to take the ouput of the random forest classifier to classify electricity vs. no electricity
  - Use VIIRS nighttime dataset and `maxprojection_VIIRS`
- [ ] Calculate thresholds for what qualifies as having electricity


## Our Project Proposal
[kMM Classifier Proposal - Safe, Stretch, Bold](https://docs.google.com/presentation/d/18HdFSH5HeOw_c3_VcHzQ2yMkJPK6Sddl-p0hwJ8RZXs/edit?usp=sharing)


<a href="https://docs.google.com/presentation/d/18HdFSH5HeOw_c3_VcHzQ2yMkJPK6Sddl-p0hwJ8RZXs/edit?usp=sharing">
  <img src="https://github.com/cs175cv-s2024/final-project-kmm-classifier/assets/60128757/3688aa8b-3abc-44d4-907f-830f818abec1" alt="Project Proposal" width="60%; height: auto">
</a>

## Final Links
[Technical Memorandum](https://docs.google.com/document/d/1A6dgTovOp_WDhmoUxQ9LbWnWVLgJbqUmYb9XirHIXCI/edit?usp=sharing)

[Final Presentation Slides](https://docs.google.com/presentation/d/1B8fDvT2_o-qfTbQsTG-V65KCur3RKCPd1jsFepa6k8o/edit?usp=sharing)

[Final Presentation Recording](https://youtu.be/eBG-9rsoqnA)

[Final Presentation Poster](https://docs.google.com/presentation/d/1kHa3TOPUpb5FEkLUM7esWrIA2djC7gMBXTiMt8S4M_k/edit?usp=sharing)


## Reference Papers
- [Mapping New Informal Settlements Using Machine Learning and Time Series Satellite Images](https://ieeexplore.ieee.org/abstract/document/9311041)
- [Detection of rural electrification in Africa using DMSP-OLS night lights imagery](https://www.tandfonline.com/doi/full/10.1080/01431161.2013.833358)
