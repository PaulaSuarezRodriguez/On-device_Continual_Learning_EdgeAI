# On-device_Continual_Learning_EdgeAI

## Setting-up the environment 

To execute the software code, the Conda environment contained in "environment.yml" is required. This project was developed and evaluated using the 
Conda environment contained in "environment.yml". For this reason, the recommended method for reproducing the software code is to use the provided 
environment.yml file to create a Conda environment. 

The environment.yml file provides a more complete description of the original Conda environment, including the Python version, Conda-managed dependencies, 
Conda packages, package versions, channels, and any pip-installed dependencies included in the environment. Using this file therefore
provides the closest reproduction of the environment in which the experiments were originally conducted.

Nonetheless, a "requirements.txt" file is also provided as an alternative. Although requirements.txt provides the required Python packages and their 
versions, it does not describe the complete original Conda environment in the same way as environment.yml. Consequently, recreating the environment 
from environment.yml is the recommended approach when attempting to reproduce the reported experimental results. The requirements.txt file is provided
primarily for convenience of the marker in case an alternative to yml is required.

## Running the experiments 

First, run Load_cifar100.py. This script will download the CIFAR-100 data if it has not yet been downloaded. 
It also performs essential data preparation, so it must be executed regardless of whether the CIFAR-100 dataset
has already been downloaded or not. If the CIFAR-100 dataset has been downloaded, running this script will not
download it again.

Then, to train any of the specialised models, run their respective scripts. Then, to produce the MoE global model from these specialised models, run 
Train_Gate_LwF.py and then MoE_pipeline.py. However, all models resulting from the experiments I conducted can be found 
in folders specialised_models and specialised_models_BASELINE. To evaluate these models, run script Evaluate_BASELINE.py. This is the case 
for all models except the final MoE model (MoE_pipeline.py) and the MoE baselines 
(MoE_TASK-IL_BASELINE.py and MoE_NO_OOD_BASELINE.py), which need their respective scripts executed for the models to be evaluated.

Whether to re-run the experiments or to evaluate the models in folders specialised_models and specialised_models_BASELINE, you will have to change the 
file path whenever the models are loaded into the scripts from the location where the project and relevant folders are located in your machine after downloading the 
project repository.