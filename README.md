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

## Architecture

![CS 175 Final Pipeline (4)](https://github.com/cs175cv-s2024/final-project-kmm-classifier/assets/92563733/f80e1dd7-0d9b-4ba8-ad0e-4d57c708b6b8)


## To-Dos
#### Random Forest Classifier
- [ ] Create a new file called `random_forest_classifier.py` inside `models/supervised`, which contains our PyTorch implementation of random forest model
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

#### Stretch
- [ ] Develop the electricity classification into a model instead of an algorithm if desired


## Our Project Proposal
[kMM Classifier Proposal - Safe, Stretch, Bold](https://docs.google.com/presentation/d/18HdFSH5HeOw_c3_VcHzQ2yMkJPK6Sddl-p0hwJ8RZXs/edit?usp=sharing)

<a href="https://docs.google.com/presentation/d/18HdFSH5HeOw_c3_VcHzQ2yMkJPK6Sddl-p0hwJ8RZXs/edit?usp=sharing">
  <img src="https://github.com/cs175cv-s2024/final-project-kmm-classifier/assets/60128757/3688aa8b-3abc-44d4-907f-830f818abec1" alt="Project Proposal" width="60%; height: auto">
</a>

## Reference Papers
- [Mapping New Informal Settlements Using Machine Learning and Time Series Satellite Images](https://ieeexplore.ieee.org/abstract/document/9311041)
