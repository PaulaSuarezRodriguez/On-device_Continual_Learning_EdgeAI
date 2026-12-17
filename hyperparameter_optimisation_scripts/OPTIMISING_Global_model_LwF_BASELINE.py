import sys
from pathlib import Path
# Put the repository root on the import path so this script can import the modules at the root
# (Config_Jetson, Load_cifar100_Jetson, ...) and the scripts in the other folders, wherever it is run from.
REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from avalanche.training.templates.base import TExperienceType, _experiences_parameter_as_iterable, \
    _group_experiences_by_stream

from Config_Jetson import set_seed

set_seed()  # supposedly ensuring seed in split_validation_class_balanced since this method does not have a seed parameter when split_validation_class_balanced is used and instead pulls from the PyTorch Global Number Generator
from Config_Jetson import set_device
import torch

DEVICE = set_device()
if DEVICE is None:
    # Fallback in case Config.set_device() does not return the device: pick the GPU directly when available
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEVICE = torch.device(DEVICE)
print(f"Training device: {DEVICE}" + (f" ({torch.cuda.get_device_name(DEVICE)})" if DEVICE.type == "cuda" else ""))
from Config_Jetson import SEED
from avalanche.training.determinism.rng_manager import RNGManager

RNGManager.set_random_seeds(SEED)
from ResNet20_DynamicModel_Jetson import ResNet20_DynamicModel
from avalanche.benchmarks.scenarios.supervised import class_incremental_benchmark
from avalanche.benchmarks.utils.data import make_avalanche_dataset
from avalanche.benchmarks.utils.data_attribute import DataAttribute
from avalanche.benchmarks.utils.classification_dataset import ClassificationDataset
import numpy as np

from collections.abc import \
    Iterable
import os.path
from typing import (
    Any,
    BinaryIO,
    IO,
    Union,
)
from typing_extensions import TypeAlias

FILE_LIKE: TypeAlias = Union[str, os.PathLike, BinaryIO, IO[bytes]]

from avalanche.benchmarks import CLExperience, CLStream
from avalanche.evaluation.metrics import loss_metrics
from avalanche.logging import InteractiveLogger
import torch.nn.init as init
from avalanche.training.templates.common_templates import SupervisedTemplate
from typing import Callable, Sequence, Union, List
from pathlib import Path
from copy import copy
import copy
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data.dataset import Dataset
from avalanche.benchmarks.utils import AvalancheDataset
from avalanche.training.templates.base_sgd import PeriodicEval
from avalanche.training.plugins.clock import Clock

from avalanche.core import BasePlugin
from avalanche.training.plugins.evaluation import (
    EvaluationPlugin,
    default_evaluator,
)
from avalanche.training.templates.strategy_mixin_protocol import (
    TMBOutput,
    TMBInput, )

from typing import Optional
import pickle
from avalanche.training.plugins import SupervisedPlugin
import torch

DEBUG = False
DEBUG_2 = False
print(
    "\n\n\n################################ HERE BEGINS Train_ResNet20_Objects_and_Vehicles.py ################################ \n\n\n")


resnet20_global_model = ResNet20_DynamicModel(num_classes=0)

from training_scripts.Train_ResNet20_Outdoors_LwF import avl_train
avl_train_outdoors = avl_train
from training_scripts.Train_ResNet20_Nature_LwF import avl_train
avl_train_nature = avl_train
from training_scripts.Train_ResNet20_People_LwF import avl_train
avl_train_people = avl_train
from training_scripts.Train_ResNet20_Objects_and_Vehicles_LwF import avl_train
avl_train_objects_and_vehicles = avl_train

print("len(avl_train_outdoors)",len(avl_train_outdoors))
count_el = 0
if DEBUG_2:
    for i in avl_train_outdoors.targets:
        print("Index:",count_el, "|| for i in avl_train_outdoors.targets:",i)
        count_el += 1

count_el = 0
outdoors_avalanche_dataset_train = AvalancheDataset([avl_train_outdoors],indices=[i for i in range(2400)])
if DEBUG_2:
    for i in outdoors_avalanche_dataset_train.targets:
        print("Index:",count_el, "|| for i in outdoors_avalanche_dataset_train.targets:",i)
        count_el += 1

print("len(avl_train_nature)",len(avl_train_nature))
count_el = 0
if DEBUG_2:
    for i in avl_train_nature.targets:
        print("Index:",count_el, "|| for i in avl_train_nature.targets:",i)
        count_el += 1

count_el = 0
nature_avalanche_dataset_train = AvalancheDataset([avl_train_nature],indices=[i for i in range(3600)])
if DEBUG_2:
    for i in nature_avalanche_dataset_train.targets:
        print("Index:",count_el, "|| for i in nature_avalanche_dataset_train.targets:",i)
        count_el += 1

print("len(avl_train_people)",len(avl_train_people))
count_el = 0
if DEBUG_2:
    for i in avl_train_people.targets:
        print("Index:",count_el, "|| for i in avl_train_people.targets:",i)
        count_el += 1

count_el = 0
people_avalanche_dataset_train = AvalancheDataset([avl_train_people],indices=[i for i in range(1200)])
if DEBUG_2:
    for i in people_avalanche_dataset_train.targets:
        print("Index:",count_el, "|| for i in people_avalanche_dataset_train.targets:",i)
        count_el += 1

print("len(avl_train_objects_and_vehicles)",len(avl_train_objects_and_vehicles))
count_el = 0
if DEBUG_2:
    for i in avl_train_objects_and_vehicles.targets:
        print("Index:",count_el, "|| for i in avl_train_objects_and_vehicles.targets:",i)
        count_el += 1

count_el = 0
objects_and_vehicles_avalanche_dataset_train = AvalancheDataset([avl_train_objects_and_vehicles])
if DEBUG_2:
    for i in objects_and_vehicles_avalanche_dataset_train.targets:
        print("Index:",count_el, "|| for i in objects_and_vehicles_avalanche_dataset_train.targets:",i)
        count_el += 1

count_el = 0
global_model_lwf_baseline_avalanche_dataset_train = AvalancheDataset([outdoors_avalanche_dataset_train ,nature_avalanche_dataset_train, people_avalanche_dataset_train ,objects_and_vehicles_avalanche_dataset_train])
if DEBUG_2:
    for i in global_model_lwf_baseline_avalanche_dataset_train.targets:
        print("Index:",count_el, "|| for i in global_model_lwf_baseline_avalanche_dataset_train.targets:",i)
        count_el += 1

count_el = 0
if DEBUG_2:
    for i in global_model_lwf_baseline_avalanche_dataset_train.coarse_label:
        print("Index:",count_el, "|| for i in global_model_lwf_baseline_avalanche_dataset_train.coarse_label:",i)
        count_el += 1

avl_train = make_avalanche_dataset(global_model_lwf_baseline_avalanche_dataset_train)


from training_scripts.Train_ResNet20_Outdoors_LwF import avl_val
avl_val_outdoors = avl_val
from training_scripts.Train_ResNet20_Nature_LwF import avl_val
avl_val_nature = avl_val
from training_scripts.Train_ResNet20_People_LwF import avl_val
avl_val_people = avl_val
from training_scripts.Train_ResNet20_Objects_and_Vehicles_LwF import avl_val
avl_val_objects_and_vehicles = avl_val

print("len(avl_val_outdoors)",len(avl_val_outdoors))
count_el = 0
if DEBUG_2:
    for i in avl_val_outdoors.targets:
        print("Index:",count_el, "|| for i in avl_val_outdoors.targets:",i)
        count_el += 1

count_el = 0
outdoors_avalanche_dataset_val = AvalancheDataset([avl_val_outdoors],indices=[i for i in range(600)])
if DEBUG_2:
    for i in outdoors_avalanche_dataset_val.targets:
        print("Index:",count_el, "|| for i in outdoors_avalanche_dataset_val.targets:",i)
        count_el += 1

print("len(avl_val_nature)",len(avl_val_nature))
count_el = 0
if DEBUG_2:
    for i in avl_val_nature.targets:
        print("Index:",count_el, "|| for i in avl_val_nature.targets:",i)
        count_el += 1

count_el = 0
nature_avalanche_dataset_val = AvalancheDataset([avl_val_nature],indices=[i for i in range(900)])
if DEBUG_2:
    for i in nature_avalanche_dataset_val.targets:
        print("Index:",count_el, "|| for i in nature_avalanche_dataset_val.targets:",i)
        count_el += 1

print("len(avl_val_people)",len(avl_val_people))
count_el = 0
if DEBUG_2:
    for i in avl_val_people.targets:
        print("Index:",count_el, "|| for i in avl_val_people.targets:",i)
        count_el += 1

count_el = 0
people_avalanche_dataset_val = AvalancheDataset([avl_val_people],indices=[i for i in range(300)])
if DEBUG_2:
    for i in people_avalanche_dataset_val.targets:
        print("Index:",count_el, "|| for i in people_avalanche_dataset_val.targets:",i)
        count_el += 1

print("len(avl_val_objects_and_vehicles)",len(avl_val_objects_and_vehicles))
count_el = 0
if DEBUG_2:
    for i in avl_val_objects_and_vehicles.targets:
        print("Index:",count_el, "|| for i in avl_val_objects_and_vehicles.targets:",i)
        count_el += 1

count_el = 0
objects_and_vehicles_avalanche_dataset_val = AvalancheDataset([avl_val_objects_and_vehicles])
if DEBUG_2:
    for i in objects_and_vehicles_avalanche_dataset_val.targets:
        print("Index:",count_el, "|| for i in objects_and_vehicles_avalanche_dataset_val.targets:",i)
        count_el += 1

count_el = 0
global_model_lwf_baseline_avalanche_dataset_val = AvalancheDataset([outdoors_avalanche_dataset_val ,nature_avalanche_dataset_val, people_avalanche_dataset_val ,objects_and_vehicles_avalanche_dataset_val])
if DEBUG_2:
    for i in global_model_lwf_baseline_avalanche_dataset_val.targets:
        print("Index:",count_el, "|| for i in global_model_lwf_baseline_avalanche_dataset_val.targets:",i)
        count_el += 1

count_el = 0
if DEBUG_2:
    for i in global_model_lwf_baseline_avalanche_dataset_val.coarse_label:
        print("Index:",count_el, "|| for i in global_model_lwf_baseline_avalanche_dataset_val.coarse_label:",i)
        count_el += 1

avl_val = make_avalanche_dataset(global_model_lwf_baseline_avalanche_dataset_val)


from training_scripts.Train_ResNet20_Outdoors_LwF import avl_test
avl_test_outdoors = avl_test
from training_scripts.Train_ResNet20_Nature_LwF import avl_test
avl_test_nature = avl_test
from training_scripts.Train_ResNet20_People_LwF import avl_test
avl_test_people = avl_test
from training_scripts.Train_ResNet20_Objects_and_Vehicles_LwF import avl_test
avl_test_objects_and_vehicles = avl_test

from itertools import chain

print("len(avl_test_outdoors)",len(avl_test_outdoors))
count_el = 0
if DEBUG:
    for i in avl_test_outdoors.targets:
        print("Index:",count_el, "|| for i in avl_test_outdoors.targets:",i)
        count_el += 1

count_el = 0
#outdoors: new_to_original: {0: 12, 1: 17, 2: 23, 3: 33, 4: 37, 5: 49, 6: 60, 7: 68, 8: 71, 9: 76}
outdoors_avalanche_dataset_test = AvalancheDataset([avl_test_outdoors], indices=[i for i in chain(range(200, 300), range(800, 900), range(900, 1000), range(400, 500), range(100, 200), range(600, 700))])
if DEBUG:
    for i in outdoors_avalanche_dataset_test.targets:
        print("Index:",count_el, "|| for i in outdoors_avalanche_dataset_test.targets:",i)
        count_el += 1

print("len(avl_test_nature)",len(avl_test_nature))
count_el = 0
if DEBUG:
    for i in avl_test_nature.targets:
        print("Index:",count_el, "|| for i in avl_test_nature.targets:",i)
        count_el += 1

count_el = 0
# nature new_to_original: {0: 0, 1: 47, 2: 51, 3: 52, 4: 53, 5: 54, 6: 56, 7: 57, 8: 59}
#[i for i in chain(range(1400, 1500), range(800, 900), range(600, 700), range(900, 1000), range(400, 500), range(700, 800), range(0, 100), range(1100, 1200))]
nature_avalanche_dataset_test = AvalancheDataset([avl_test_nature],indices=[i for i in chain(range(1400, 1500), range(800, 900), range(600, 700), range(900, 1000),range(100, 200), range(400, 500), range(700, 800), range(0, 100), range(1100, 1200))])#,indices=[i for i in range(900)])
if DEBUG:
    for i in nature_avalanche_dataset_test.targets:
        print("Index:",count_el, "|| for i in nature_avalanche_dataset_test.targets:",i)
        count_el += 1

print("len(avl_test_people)",len(avl_test_people))
count_el = 0
if DEBUG:
    for i in avl_test_people.targets:
        print("Index:",count_el, "|| for i in avl_test_people.targets:",i)
        count_el += 1

count_el = 0
#people new_to_original: {0: 2, 1: 11, 2: 35, 3: 46, 4: 98}
people_avalanche_dataset_test = AvalancheDataset([avl_test_people],indices=[i for i in chain(range(0, 100), range(400, 500), range(200, 300))])#,indices=[i for i in range(900)])
if DEBUG:
    for i in people_avalanche_dataset_test.targets:
        print("Index:",count_el, "|| for i in people_avalanche_dataset_test.targets:",i)
        count_el += 1

print("len(avl_test_objects_and_vehicles)",len(avl_test_objects_and_vehicles))
count_el = 0
#new_to_original: {5, 8, 9, 10, 13, 16, 20, 22, 25, 28, 39, 40, 41, 48, 58, 61, 69, 81, 84, 85, 86, 87, 89, 90, 94}
if DEBUG:
    for i in avl_test_objects_and_vehicles.targets:
        print("Index:",count_el, "|| for i in avl_test_objects_and_vehicles.targets:",i)
        count_el += 1

count_el = 0
objects_and_vehicles_avalanche_dataset_test = AvalancheDataset(
    [avl_test_objects_and_vehicles],
    indices=[
        i for i in chain(
            range(200, 300),    # 5
            range(2000, 2100),  # 8
            range(1400, 1500),  # 9
            range(300, 400),    # 10
            range(500, 600),    # 13
            range(0, 100),      # 16
            range(1300, 1400),  # 20
            range(1700, 1800),  # 22
            range(400, 500),    # 25
            range(2200, 2300),  # 28
            range(2100, 2200),  # 39
            range(900, 1000),   # 40
            range(600, 700),    # 41
            range(800, 900),    # 48
            range(100, 200),    # 58
            range(1100, 1200),  # 61
            range(1200, 1300),  # 69
            range(1600, 1700),  # 81
            range(1800, 1900),  # 84
            range(700, 800),    # 85
            range(2400, 2500),  # 86
            range(1900, 2000),  # 87
            range(1500, 1600),  # 89
            range(2300, 2400),  # 90
            range(1000, 1100),  # 94
        )
    ]
)
if DEBUG:
    for i in objects_and_vehicles_avalanche_dataset_test.targets:
        print("Index:",count_el, "|| for i in objects_and_vehicles_avalanche_dataset_test.targets:",i)
        count_el += 1

count_el = 0
global_model_lwf_baseline_avalanche_dataset_test = AvalancheDataset([outdoors_avalanche_dataset_test ,nature_avalanche_dataset_test, people_avalanche_dataset_test ,objects_and_vehicles_avalanche_dataset_test])

if DEBUG:
    for i in global_model_lwf_baseline_avalanche_dataset_test.targets:
        print("Index:",count_el, "|| for i in global_model_lwf_baseline_avalanche_dataset_test.targets:",i)
        count_el += 1

count_el = 0
if DEBUG:
    for i in global_model_lwf_baseline_avalanche_dataset_test.coarse_label:
        print("Index:",count_el, "|| for i in global_model_lwf_baseline_avalanche_dataset_test.coarse_label:",i)
        count_el += 1

avl_test = make_avalanche_dataset(global_model_lwf_baseline_avalanche_dataset_test)


if DEBUG:
    print(
        "type(objects_and_vehicles_specialised_models_train_subset.dataset) AFTER BEING PASSED TO make_avalanche_dataset and re-named avl_train",
        type(avl_train))
    print(
        "type(objects_and_vehicles_specialised_models_val_subset.dataset) AFTER BEING PASSED TO make_avalanche_dataset and re-named avl_val",
        type(avl_val))

    print("Print avl_train AFTER BEING PASSED TO make_avalanche_dataset and re-named avl_train:\n", avl_train)
    print("Print avl_val AFTER BEING PASSED TO make_avalanche_dataset and re-named avl_val:\n", avl_val)

avl_train = ClassificationDataset(
    [avl_train],
    data_attributes=[DataAttribute(global_model_lwf_baseline_avalanche_dataset_train.coarse_label, "coarse_label"),
                     DataAttribute(global_model_lwf_baseline_avalanche_dataset_train.targets, "targets")],
)
avl_val = ClassificationDataset(
    [avl_val],
    data_attributes=[DataAttribute(global_model_lwf_baseline_avalanche_dataset_val.coarse_label, "coarse_label"),
                     DataAttribute(global_model_lwf_baseline_avalanche_dataset_val.targets, "targets")],
)
avl_test = ClassificationDataset(
    [avl_test],
    data_attributes=[DataAttribute(global_model_lwf_baseline_avalanche_dataset_test.coarse_label, "coarse_label"),
                     DataAttribute(global_model_lwf_baseline_avalanche_dataset_test.targets, "targets")],
)


if DEBUG:
    print("Type avl_train AFTER being passed to ClassificationDataset", type(avl_train))
    print("Type avl_val AFTER being passed to ClassificationDataset", type(avl_val))

    print("Print avl_train:\n", avl_train)
    print("Print avl_val:\n", avl_val)

print(
    "Print avl_train.targets.uniques (AS .targets IS A DataAttribute AND THE ONLY WAY TO ACCESS AND PRINT ITS ACTUAL ELEMENTS/VALUES IS USING ATTRIBUTE .uniques):",
    avl_train.targets.uniques)
print(
    "Print max(avl_train.targets.uniques) in order to be aware of the value that due to the library bug will be assigned to num_classes no matter what my code does (and in this way better mitigate, follow, identify and debug the consequence of such bug):",
    max(avl_train.targets.uniques))
print(
    "Print len(avl_train.targets.uniques) to know the NUMBER OF FINE CLASSES within the specialised_models_superclasses group of which the specialised subset (e.g. global_model_lwf_baseline_train_subset) that is avl_train is composed:",
    len(avl_train.targets.uniques))  # print number of classes
print(
    "IMPORTANT! Print sorted(avl_train.targets.uniques) AS THIS WILL BE THE OBJECT PASSED TO class_order IN class_incremental_benchmark TO AVOID/AS A WORK-AROUND TO THE num_classes BUG IN THE LIBRARY CODE, since by provideing a class_order, 'class_order = torch.randperm(num_classes).tolist()' within 'if class_order is None:' IS AVOIDED!",
    sorted(avl_train.targets.uniques))  # print class_order

# SET-UP WHICH GAVE WHAT IS CURRENTLY BEING USED AS "best config of hyperparameters" despite not matching the
# current/final division of global classes per experience. The script has been updated to include a benchmark that does
# reflect the current/final division in case I decide to re-run the script and find the actual best hyperparameters config
# for this set-up:

#class_order = [12, 17, 0, 47, 51, 2, 5, 8, 9, 10, 13, 16, 20, 22, 23, 33, 52, 53, 54, 11, 25, 28, 39, 40, 41, 48, 58, 61, 37, 49, 56, 57, 59, 35, 69, 81, 84, 85, 86, 87, 89, 90, 94]
#global_model_lwf_baseline_benchmark = class_incremental_benchmark({"train": avl_train, "valid": avl_val, "test": avl_test},class_order=class_order, num_classes_per_exp=[14, 14, 15, 52])


class_order = [12, 17, 0, 47, 51, 2, 11, 5, 8, 9, 10, 13, 16, 20, 22, 23, 33, 52, 53, 54, 35, 46, 25, 28, 39, 40, 41,
               48, 58, 61, 37, 49, 56, 57, 59, 69, 81, 84, 85, 86, 87, 89, 90, 94, 98]

global_model_lwf_baseline_benchmark = class_incremental_benchmark(
    {"train": avl_train, "valid": avl_val, "test": avl_test},
    class_order=class_order, num_classes_per_exp=[13, 16, 16, 54])

def map_labels_expanding_classifier_benchmark(ds, class_to_idx_new=None):
    """
    Map labels using provided mapping, or build a new one.
    Allows caller to control state management.
    """
    if class_to_idx_new is None:
        class_to_idx_new = {}

    for fine_label in ds:
        fine_label_item = fine_label
        if fine_label_item not in class_to_idx_new.keys():
            class_to_idx_new[fine_label_item] = len(class_to_idx_new)

    return class_to_idx_new


class_to_idx_new = map_labels_expanding_classifier_benchmark(class_order)
print("class_to_idx_new:", class_to_idx_new)

def new_to_original_creation(new_to_original=None):
    if new_to_original is None:
        new_to_original = {}

    for original_label, new_idx in class_to_idx_new.items():
        new_to_original[new_idx] = original_label
    return new_to_original

new_to_original = new_to_original_creation()
print("new_to_original:", new_to_original)

for i, exp in enumerate(global_model_lwf_baseline_benchmark.train_stream):
    print("print(i, exp.classes_in_this_experience -- global_model_lwf_baseline_benchmark)", i,
          exp.classes_in_this_experience)


print("Print global_model_lwf_baseline_benchmark:", global_model_lwf_baseline_benchmark)
print('Print global_model_lwf_baseline_benchmark.streams["train"]',
      global_model_lwf_baseline_benchmark.streams["train"])
print('Print global_model_lwf_baseline_benchmark.streams["valid"]',
      global_model_lwf_baseline_benchmark.streams["valid"])

# IMPORTANT!!!!! This time, we do want to keep these as streams and NOT to further divide each stream into its composing experiences. This time,
# since class_incremental_benchmark is actually being used to create a CLScenario for use in training in a class-IL manner, and NOT as functionality
# for splitting the dataset into specialised model subsets (as we did previously in Load_Cifar100_v7.py, when class_incremental_benchmark was used
# last), we want to keep the stream objects intact without breaking them apart into its composing experience objects, as the experience objects are
# to be managed by the Avalanche training functionality/training loop to ensure the specialised model is trained in a class_IL manner with each
# experience being used for a subsequent incremental training round.
global_model_lwf_baseline_train_stream_class_il = global_model_lwf_baseline_benchmark.streams["train"]
global_model_lwf_baseline_val_stream_class_il = global_model_lwf_baseline_benchmark.streams["valid"]
global_model_lwf_baseline_test_stream_class_il = global_model_lwf_baseline_benchmark.streams["test"]

if DEBUG:
    for i, exp in enumerate(global_model_lwf_baseline_train_stream_class_il):
        print("print(i, exp.classes_in_this_experience -- global_model_lwf_baseline_train_stream_class_il)", i,
              exp.classes_in_this_experience)

    for i, exp in enumerate(global_model_lwf_baseline_val_stream_class_il):
        print("print(i, exp.classes_in_this_experience -- global_model_lwf_baseline_val_stream_class_il)", i,
              exp.classes_in_this_experience)

    print(
        "type(global_model_lwf_baseline_train_stream_class_il -- OBJECT THROUGH WHICH TRAINING LOOP IS CURRENTLY ITERATING)",
        type(global_model_lwf_baseline_train_stream_class_il))
    print(
        "type(global_model_lwf_baseline_train_stream_class_il.exps_iter -- OBJECT THROUGH WHICH TRAINING LOOP HAS BEEN SET TO ITERATE THROUGH IN THE PAST FOR TESTING EFFECTS)",
        type(global_model_lwf_baseline_train_stream_class_il.exps_iter))
    print(
        'type(global_model_lwf_baseline_benchmark.train_stream -- OBJECT THROUGH WHICH TRAINING LOOP HAS BEEN SET TO ITERATE THROUGH IN THE PAST FOR TESTING EFFECTS',
        type(global_model_lwf_baseline_benchmark.train_stream),
        'ALSOOOOOO, benchmark.train_stream KNOWN TO BE EQUAL TO benchmark.streams["train"]); CHECK TO VERIFY')
    print("type(global_model_lwf_baseline_train_stream_class_il.exps_iter[0])",
          type(global_model_lwf_baseline_train_stream_class_il.exps_iter[0]))




class LwFBaseline(SupervisedTemplate):
    def __init__(
            self,
            model: nn.Module,
            lr=0.001,
            momentum=0.9,
            weight_decay=5e-4,
            lr_decay_factor: float = 0.1,
            lr_decay_every: float = 1.0,
            temperature=2.0,
            alpha=1.0,
            train_mb_size: int = 1,
            train_epochs: int = 1,
            eval_mb_size: Optional[int] = None,
            device: Union[str, torch.device] = "cpu",
            patience: int = 0,
            ft_shared_after: int = 5,
            plugins: Optional[List[SupervisedPlugin]] = None,
            evaluator: Union[
                EvaluationPlugin, Callable[[], EvaluationPlugin]
            ] = default_evaluator,
            eval_every=-1,
            peval_mode="epoch"
    ):
        self.results = {}
        self.num_new_classes = 0
        self.patience = patience
        self.original_alpha = alpha
        self.original_lr = lr

        self.plugins: List[BasePlugin] = [] if plugins is None else list(plugins)
        """ List of `SupervisedPlugin`s. """
        self.adapted_dataset = None
        self.optimized_param_id = None
        self.model = model
        self.device = torch.device(device)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.lr_decay_factor = lr_decay_factor  # 'Multiply lr by this much every step of decay'
        self.lr_decay_every = lr_decay_every  # 'Step decay every this many epochs'

        self.temperature = temperature
        self.alpha = alpha
        self.ft_shared_after = ft_shared_after

        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=self.lr,
            momentum=self.momentum,
            weight_decay=self.weight_decay,
        )

        self.criterion = nn.CrossEntropyLoss()
        self.dataloader: Iterable[Any] = []
        """ Dataloader. """

        self.mbatch: Optional[TMBInput] = None
        """ Current mini-batch. """

        self.mb_output: Optional[TMBOutput] = None
        """ Model's output computed on the current mini-batch. """

        self.train_epochs: int = train_epochs
        """ Number of training epochs. """

        self.train_mb_size: int = train_mb_size
        """ Training mini-batch size. """

        self.eval_mb_size: int = train_mb_size if eval_mb_size is None else eval_mb_size
        """ Eval mini-batch size. """

        self.retain_graph: bool = False
        """ Retain graph when calling loss.backward(). """

        if evaluator is None:
            evaluator = EvaluationPlugin()
        elif callable(evaluator):
            evaluator = evaluator()

        self.plugins.append(evaluator)  # type: ignore
        self.evaluator: EvaluationPlugin = evaluator
        """ EvaluationPlugin used for logging and metric computations. """

        # Configure periodic evaluation.
        assert peval_mode in {"experience", "epoch", "iteration"}
        self.eval_every = eval_every
        peval = PeriodicEval(eval_every, peval_mode)
        self.plugins.append(peval)

        self.clock: Clock = Clock()
        """ Incremental counters for strategy events. """
        # WARNING: Clock needs to be the last plugin, otherwise
        # counters will be wrong for plugins called after it.
        self.plugins.append(self.clock)

        # Teacher from previous experience
        self.teacher = None
        self.teacher_classes = []

        # Classes learned before current experience
        self.old_classes = set()

        # Track accuracy after training each experience
        self.experience_accuracies = {}  # {exp_id: {exp_id: accuracy}}
        self.experience_losses = {}  # {exp_id: {exp_id: loss}}

        # check plugin compatibility
        self._check_plugin_compatibility()

        ###################################################################
        # State variables. These are updated during the train/eval loops. #
        ###################################################################
        self.experience: Optional[TExperienceType] = None
        """ Current experience. """

        self.is_training: bool = False
        """ True if the strategy is in training mode. """

        self.current_eval_stream: Iterable[TExperienceType] = []
        """ Current evaluation stream. """

        self._distributed_check: bool = False
        """
        Internal flag used to verify the support for distributed
        training only once.
        """

        ###################################################################
        # Other variables #
        ###################################################################
        self._eval_streams: Optional[List[List[CLExperience]]] = None

    def distillation_loss(self, student_logits, teacher_logits, scale):

        T = self.temperature

        student_log_probs = F.log_softmax(
            student_logits / T,
            dim=1,
        )

        teacher_probs = F.softmax(
            teacher_logits / T,
            dim=1,
        )

        if MATCH_AUTHOR_DISTILL:  # Match authors' implementation --> F.kl_div(...) * number_of_outputs

            print(f"  scale used in dist_loss: {scale}")
            kl_divergence = F.kl_div(student_log_probs, teacher_probs,
                                     reduction="batchmean") * scale

        if MATCH_AUTHOR_DISTILL == False:
            kl_divergence = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (T ** 2)

        return kl_divergence

    def train(
            self,
            experiences: Union[TExperienceType, Iterable[TExperienceType]],
            eval_streams: Optional[
                Sequence[Union[TExperienceType, Iterable[TExperienceType]]]
            ] = None,
            **kwargs,
    ):
        if not self._distributed_check:
            # Checks if the strategy elements are compatible with
            # distributed training
            self._check_distributed_training_compatibility()
            self._distributed_check = True

        self.is_training = True
        self._stop_training = False

        self.model.to(self.device)

        # Normalize training and eval data.
        experiences_list: Iterable[TExperienceType] = (
            _experiences_parameter_as_iterable(experiences)
        )

        if eval_streams is None:
            eval_streams = [experiences_list]

        self._eval_streams = _group_experiences_by_stream(eval_streams)

        for self.experience in experiences_list:
            self._before_training_exp(**kwargs)
            self.expand_classifier(self.model, self.experience)  # IMPORTANT: recreate optimizer after classifier expansion. This is now done from the body of expand_classifier()
            self.train_experience(self.experience, eval_streams, **kwargs)
            # After training each experience, evaluate on ALL previous experiences AND Compute and print backward transfer
            self.evaluate_all_experiences(self.experience, eval_streams)
            self._after_training_exp(**kwargs)
        self._after_training(**kwargs)
        self._train_cleanup()

    def train_experience(self, experience: CLExperience, eval_streams=None, **kwargs):
        c = 0
        loss_c = 0
        prev_epoch_loss = 100
        prev_epoch_acc = 0
        best_acc_so_far = 0
        accuracies = []

        if eval_streams is None:
            eval_streams = [experience]
        for i, exp in enumerate(eval_streams):
            if not isinstance(exp, Iterable):
                eval_streams[i] = [exp]
        for _ in range(self.train_epochs):

            self.is_training = True
            self.model.train()
            self._before_training_epoch(**kwargs)

            if self._stop_training:  # Early stopping
                self._stop_training = False
                break

            print(
                f"\n\n***** MY train_experience() IS EXECUTING FOR Experience {experience.current_experience} *****\n\n")

            print(
                f"\n***** EXECUTING Epoch {_} OF Experience {experience.current_experience} --- from inside train_experience() *****\n")
            total_ce = 0.0
            total_dist = 0.0
            total_loss = 0.0
            n = 0
            mini_batch_loss = 0.0
            mini_batch_acc = 0.0
            num_batches = 0

            for self.mbatch in self.dataloader:
                self.is_training = True
                self.model.train()

                self.unpack_minibatch()

                targets = self.map_targets()

                self._before_training_iteration(**kwargs)


                self.optimizer.zero_grad()

                # ------------------------------------------------
                # Current model
                # ------------------------------------------------
                self._before_forward(**kwargs)
                self.mb_output = self.model(self.mb_x)
                self._after_forward(**kwargs)

                # ------------------------------------------------
                # Ordinary CE loss for current experience
                # ------------------------------------------------

                ce_loss = self.criterion(
                    self.mb_output,
                    targets,
                )

                # ------------------------------------------------
                # LwF -- single teacher
                # ------------------------------------------------
                if self.teacher is not None:
                    with torch.no_grad():
                        teacher_logits = self.teacher(self.mb_x)

                    # Only old classes
                    for classes in self.teacher_classes:
                        class_indices = torch.tensor(
                            [
                                class_to_idx_new[c]
                                for c in sorted(classes)
                            ],
                            device=self.device,
                            dtype=torch.long
                        )
                    if VERBOSE:
                        print(f"  Classes (original): {sorted(classes)}")
                        print(f"  Class indices (mapped): {class_indices.tolist()}")
                        print(f"  Student output shape: {self.mb_output.shape}")
                        print(f"  Teacher output shape: {teacher_logits.shape}")

                    if VERBOSE:
                        print(f"  scale used in dist_loss: {self.mb_output.size(1)}")

                    scale = self.mb_output.size(1)

                    dist_loss = self.distillation_loss(
                        self.mb_output,
                        teacher_logits,
                        scale=scale
                    )
                    if VERBOSE:
                        # Debug: check distillation loss value
                        print(f"  CE loss : {ce_loss.item():.6f}")
                        print(
                            f"  Distillation loss (teacher {self.teacher_classes}): {dist_loss.item():.6f}")
                        print(f"self.alpha BEFORE INCREASE: {self.alpha}\n")

                    if DIFFERENCE_CE_DIST:
                        difference_ce_dist = (ce_loss.item() - dist_loss.item())
                        if difference_ce_dist > 0:
                            div = (difference_ce_dist / 0.10)
                            self.alpha = self.original_alpha + (0.10 * div)
                            if VERBOSE:
                                print(f"difference_ce_dist = (ce_loss - dist_loss) = {difference_ce_dist},\n "
                                      f"div = (difference_ce_dist/0.10) = {div},\n "
                                      f"Alpha has been increased by {(0.10 * div)} --> self.alpha = self.alpha + (0.10 * div) = {self.alpha},\n"
                                      f"self.alpha AFTER INCREASE: {self.alpha}\n"
                                      f"(self.alpha * dist_loss): {self.alpha * dist_loss}\n"
                                      f"Effective difference CE loss - Distillation loss: {ce_loss.item() - (self.alpha * dist_loss)}\n")

                    if MATCH_AUTHOR_LOSS:
                        loss = ce_loss + (self.alpha * dist_loss)
                        if VERBOSE:
                            print(
                                f"  Total loss AFTER HAVING INCREASED ALPHA, loss that is to be backpropagated: {loss.item():.6f}")
                    if MATCH_AUTHOR_LOSS == False:
                        loss = ((self.alpha * dist_loss) + ((1 - self.alpha) * ce_loss))

                else:
                    loss = ce_loss

                    dist_loss = torch.tensor(
                        0.0,
                        device=self.device,
                    )

                # ------------------------------------------------
                # Backpropagation
                # ------------------------------------------------

                loss.backward()
                if VERBOSE:
                    print(f"  Backpropagated loss: {loss.item():.6f}\n Backpropagation is occurring!")

                if FREEZING_ORIGINAL:
                    if (self.teacher is not None) and (_ <= self.ft_shared_after):

                        # Freeze shared layers
                        for module in self.model.modules():

                            if isinstance(module, (nn.Conv2d, nn.Linear)):

                                if module is not self.model.linear:

                                    if module.weight.grad is not None:
                                        module.weight.grad.zero_()

                                    if module.bias is not None:
                                        if module.bias.grad is not None:
                                            module.bias.grad.zero_()

                        # Freeze old classifier rows
                        if len(self.old_classes) > 0:

                            old_num_classes = len(self.old_classes)

                            if self.model.linear.weight.grad is not None:
                                self.model.linear.weight.grad[
                                    :old_num_classes
                                ].zero_()

                            if self.model.linear.bias.grad is not None:
                                self.model.linear.bias.grad[
                                    :old_num_classes
                                ].zero_()

                if FREEZING_ORIGINAL_BUT_INDEPENDENT_CONDITION_FOR_SHARED_LAYERS_AND_OLD_ROWS:
                    if (self.teacher is not None) and (_ <= self.ft_shared_after):

                        # Freeze shared layers
                        for module in self.model.modules():

                            if isinstance(module, (nn.Conv2d, nn.Linear)):

                                if module is not self.model.linear:

                                    if module.weight.grad is not None:
                                        module.weight.grad.zero_()

                                    if module.bias is not None:
                                        if module.bias.grad is not None:
                                            module.bias.grad.zero_()

                    # Freeze old classifier rows
                    if len(self.old_classes) > 0:

                        old_num_classes = len(self.old_classes)

                        if self.model.linear.weight.grad is not None:
                            self.model.linear.weight.grad[
                                :old_num_classes
                            ].zero_()

                        if self.model.linear.bias.grad is not None:
                            self.model.linear.bias.grad[
                                :old_num_classes
                            ].zero_()


                if FREEZING_ORIGINAL_BUT_FROM_EXPERIENCE_2_ONWARDS:
                    if (self.teacher is not None) and (_ <= self.ft_shared_after) and (experience.current_experience>=freeze_onwards):

                        # Freeze shared layers
                        for module in self.model.modules():

                            if isinstance(module, (nn.Conv2d, nn.Linear)):

                                if module is not self.model.linear:

                                    if module.weight.grad is not None:
                                        module.weight.grad.zero_()

                                    if module.bias is not None:
                                        if module.bias.grad is not None:
                                            module.bias.grad.zero_()

                        # Freeze old classifier rows
                        if len(self.old_classes) > 0:

                            old_num_classes = len(self.old_classes)

                            if self.model.linear.weight.grad is not None:
                                self.model.linear.weight.grad[
                                    :old_num_classes
                                ].zero_()

                            if self.model.linear.bias.grad is not None:
                                self.model.linear.bias.grad[
                                    :old_num_classes
                                ].zero_()

                if FREEZING_ORIGINAL_BUT_FROM_EXPERIENCE_2_ONWARDS_AND_INDEPENDENT_CONDITION_FOR_SHARED_LAYERS_AND_OLD_ROWS:
                    if (self.teacher is not None) and (_ <= self.ft_shared_after) and (experience.current_experience>=freeze_onwards):

                        # Freeze shared layers
                        for module in self.model.modules():

                            if isinstance(module, (nn.Conv2d, nn.Linear)):

                                if module is not self.model.linear:

                                    if module.weight.grad is not None:
                                        module.weight.grad.zero_()

                                    if module.bias is not None:
                                        if module.bias.grad is not None:
                                            module.bias.grad.zero_()

                    # Freeze old classifier rows
                    if len(self.old_classes) > 0:

                        old_num_classes = len(self.old_classes)

                        if self.model.linear.weight.grad is not None:
                            self.model.linear.weight.grad[
                                :old_num_classes
                            ].zero_()

                        if self.model.linear.bias.grad is not None:
                            self.model.linear.bias.grad[
                                :old_num_classes
                            ].zero_()

                if FREEZING_SHARED_LAYERS_AFTER_EPOCH_SURPASSES_ft_shared_after_AND_INDEPENDENT_OLD_ROWS:
                    if (self.teacher is not None) and (_ >= self.ft_shared_after):
                        # Freeze shared layers
                        for module in self.model.modules():

                            if isinstance(module, (nn.Conv2d, nn.Linear)):

                                if module is not self.model.linear:

                                    if module.weight.grad is not None:
                                        module.weight.grad.zero_()

                                    if module.bias is not None:
                                        if module.bias.grad is not None:
                                            module.bias.grad.zero_()

                    # Freeze old classifier rows
                    if len(self.old_classes) > 0:

                        old_num_classes = len(self.old_classes)

                        if self.model.linear.weight.grad is not None:
                            self.model.linear.weight.grad[
                                :old_num_classes
                            ].zero_()

                        if self.model.linear.bias.grad is not None:
                            self.model.linear.bias.grad[
                                :old_num_classes
                            ].zero_()

                if FREEZING_SHARED_LAYERS_AND_OLD_ROWS_AFTER_EPOCH_SURPASSES_ft_shared_after:
                    if (self.teacher is not None) and (_ >= self.ft_shared_after):
                        # Freeze shared layers
                        for module in self.model.modules():

                            if isinstance(module, (nn.Conv2d, nn.Linear)):

                                if module is not self.model.linear:

                                    if module.weight.grad is not None:
                                        module.weight.grad.zero_()

                                    if module.bias is not None:
                                        if module.bias.grad is not None:
                                            module.bias.grad.zero_()

                        # Freeze old classifier rows
                        if len(self.old_classes) > 0:

                            old_num_classes = len(self.old_classes)

                            if self.model.linear.weight.grad is not None:
                                self.model.linear.weight.grad[
                                    :old_num_classes
                                ].zero_()

                            if self.model.linear.bias.grad is not None:
                                self.model.linear.bias.grad[
                                    :old_num_classes
                                ].zero_()

                self.optimizer.step()

                # ------------------------------------------------
                # Statistics
                # ------------------------------------------------

                total_ce += ce_loss.item()
                total_dist += dist_loss.item()
                total_loss += loss.item()

                n += 1

                # Track metrics
                mini_batch_loss += loss.item()
                with torch.no_grad():
                    acc = (self.mb_output.argmax(1) == targets).float().mean()
                    mini_batch_acc += acc.item()
                num_batches += 1

                self._after_training_iteration(**kwargs)

            if VERBOSE:
                print(
                    f"Epoch {_}/{self.train_epochs} | "
                    f"CE: {total_ce / n:.6f} | "
                    f"Distil_loss: {total_dist / n:.6f} | \n"
                    f"Total (loss = ce_loss + (self.alpha * dist_loss)): {total_loss / n:.6f}\n"
                    f"self.alpha: {self.alpha}\n"
                    f"(self.alpha * dist_loss): {self.alpha * total_dist / n:.6f}\n"
                )

            # Log epoch results
            avg_loss = mini_batch_loss / num_batches
            avg_acc = mini_batch_acc / num_batches
            avg_acc = avg_acc * 100

            print(f"\n{'...' * 60}")
            print(
                f"ALTERNATIVE CODE (in testing) --> EVALUATING Epoch {_} OF Experience {experience.current_experience}")
            print(f"Epoch {_:2d}/{self.train_epochs} | "
                  f"Loss: {avg_loss:.4f} | Acc: {avg_acc:.4f}")
            print(f"{'...' * 60}")


            epoch_loss = avg_loss
            epoch_acc = avg_acc
            accuracies.append(epoch_acc)
            accuracies.sort(reverse=True)
            print(f"accuracies: {accuracies}")
            self._after_training_epoch(
                **kwargs)
            if EARLY_STOPPING_LOOP_1:
                if epoch_loss >= prev_epoch_loss:
                    loss_c += 1
                    if loss_c == self.patience - 1:
                        print(
                            f"lr before being increased at Experience {experience.current_experience}, Epoch {_}: {self.lr}")
                        self.lr = self.lr * self.lr_decay_factor
                        print(
                            f"lr after being increased at Experience {experience.current_experience}, Epoch {_}: {self.lr}")
                        c = 0

                if epoch_acc > prev_epoch_acc and prev_epoch_acc < 75:
                    # Both metrics improved - reset patience counter
                    c = 0
                    loss_c = 0
                elif epoch_acc <= prev_epoch_acc:
                    # No improvement - increment patience counter
                    c += 1
                    print(f"WARNING: Loss and accuracy did not improve during the previous epoch.")

                    if c >= self.patience:
                        print(
                            f"WARNING: The number of epochs equivalent to self.patience ({self.patience}) has been reached without improvement. Training will be stopped.")
                        self.lr = self.original_lr
                        c = 0
                        loss_c = 0
                        break
                elif epoch_acc >= 75:
                    print(
                        f"WARNING: The accuracy of experience {experience.current_experience} has reached 75%. Training will be stopped.")
                    self.lr = self.original_lr
                    c = 0
                    loss_c = 0
                    break

                prev_epoch_loss = epoch_loss
                prev_epoch_acc = epoch_acc

            if EARLY_STOPPING_LOOP_2:
                if epoch_loss >= prev_epoch_loss:
                    loss_c += 1
                    if loss_c == self.patience - 1:
                        print(
                            f"lr before being increased at Experience {experience.current_experience}, Epoch {_}: {self.lr}")
                        self.lr = self.lr * self.lr_decay_factor
                        print(
                            f"lr after being increased at Experience {experience.current_experience}, Epoch {_}: {self.lr}")
                        c = 0

                if epoch_acc > prev_epoch_acc and prev_epoch_acc < 75:
                    # Both metrics improved - reset patience counter
                    c = 0
                    loss_c = 0
                elif epoch_acc <= prev_epoch_acc:
                    # No improvement - increment patience counter
                    c += 1
                    print(f"WARNING: Loss and accuracy did not improve during the previous epoch.")

                    if c >= self.patience:
                        print(
                            f"WARNING: The number of epochs equivalent to self.patience ({self.patience}) has been reached without improvement. Training will be stopped.")
                        self.lr = self.original_lr
                        c = 0
                        loss_c = 0
                        break
                elif epoch_acc >= 75:
                    print(
                        f"WARNING: The accuracy of experience {experience.current_experience} has reached 75%. Training will be stopped.")
                    self.lr = self.original_lr
                    c = 0
                    loss_c = 0
                    break

                prev_epoch_loss = epoch_loss
                prev_epoch_acc = epoch_acc

            if EARLY_STOPPING_LOOP_3:
                if epoch_acc > accuracies[0]:
                    best_acc_so_far = epoch_acc
                    print(f"New best accuracy: {best_acc_so_far:.2f}%")
                    checkpoint_dir = Path(
                        "./checkpoints")
                    checkpoint_dir.mkdir(parents=True, exist_ok=True)
                    torch.save({
                        'epoch': _,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'loss': self.loss,
                        'experience': experience.current_experience,
                    },
                        f"./checkpoints/checkpoint_Experience_{experience.current_experience}_Best_Epoch.pkl")
                    print("Best checkpoint saved.")
                if epoch_loss >= prev_epoch_loss:
                    loss_c += 1
                    if loss_c == self.patience - 1:
                        print(
                            f"lr before being increased at Experience {experience.current_experience}, Epoch {_}: {self.lr}")
                        self.lr = self.lr * self.lr_decay_factor
                        print(
                            f"lr after being increased at Experience {experience.current_experience}, Epoch {_}: {self.lr}")
                        c = 0

                if epoch_acc > prev_epoch_acc and epoch_acc < 75:
                    # Both metrics improved - reset patience counter
                    c = 0
                    loss_c = 0
                elif epoch_acc <= prev_epoch_acc and epoch_acc < 75:
                    # No improvement - increment patience counter
                    c += 1
                    print(f"WARNING: Loss and accuracy did not improve during the previous epoch.")

                    if c >= self.patience:
                        print(
                            f"WARNING: The number of epochs equivalent to self.patience ({self.patience}) has been reached without improvement. Training will be stopped.")
                        self.lr = self.original_lr
                        c = 0
                        loss_c = 0
                        break
                elif epoch_acc >= 75:
                    print(
                        f"WARNING: The accuracy of experience {experience.current_experience} has reached 75%. Training will be stopped.")
                    self.lr = self.original_lr
                    c = 0
                    loss_c = 0
                    break

                prev_epoch_loss = epoch_loss
                prev_epoch_acc = epoch_acc

            if EARLY_STOPPING_LOOP_4:
                if epoch_acc >= accuracies[0]:
                    best_acc_so_far = epoch_acc
                    print(f"New best accuracy: {best_acc_so_far:.2f}%")
                    saved_model = copy.deepcopy(self.model)
                    print("Best checkpoint saved.")
                if epoch_loss >= prev_epoch_loss:
                    loss_c += 1
                    if loss_c == self.patience - 1:
                        print(
                            f"lr before being increased at Experience {experience.current_experience}, Epoch {_}: {self.lr}")
                        self.lr = self.lr * self.lr_decay_factor
                        print(
                            f"lr after being increased at Experience {experience.current_experience}, Epoch {_}: {self.lr}")
                        c = 0
                if epoch_acc > prev_epoch_acc and prev_epoch_acc < 75:
                    # Both metrics improved - reset patience counter
                    c = 0
                    loss_c = 0
                elif epoch_acc <= prev_epoch_acc:
                    # No improvement - increment patience counter
                    c += 1
                    print(f"WARNING: Loss and accuracy did not improve during the previous epoch.")

                    if c >= self.patience:
                        print(
                            f"WARNING: The number of epochs equivalent to self.patience ({self.patience}) has been reached without improvement. Training will be stopped.")
                        self.lr = self.original_lr
                        c = 0
                        loss_c = 0
                        break
                elif epoch_acc >= 75:
                    print(
                        f"WARNING: The accuracy of experience {experience.current_experience} has reached 75%. Training will be stopped.")
                    self.lr = self.original_lr
                    c = 0
                    loss_c = 0
                    break

                prev_epoch_loss = epoch_loss
                prev_epoch_acc = epoch_acc

            if EARLY_STOPPING_LOOP_FORMERLY_5_BUT_CHANGED_TO_CONDITIONS_THAT_RESULT_IN_WORSE_EARLY_STOPPING_LOGIC:
                if epoch_loss >= prev_epoch_loss:
                    loss_c += 1
                    if loss_c == self.patience - 1:
                        print(
                            f"lr before being increased at Experience {experience.current_experience}, Epoch {_}: {self.lr}")
                        self.lr = self.lr * self.lr_decay_factor
                        print(
                            f"lr after being increased at Experience {experience.current_experience}, Epoch {_}: {self.lr}")
                        c = 0

                if epoch_acc > prev_epoch_acc and epoch_acc < 75:
                    # Both metrics improved - reset patience counter
                    c = 0
                    loss_c = 0
                elif epoch_acc <= prev_epoch_acc and epoch_acc < 75:
                    # No improvement - increment patience counter
                    c += 1
                    print(f"WARNING: Loss and accuracy did not improve during the previous epoch.")

                    if c >= self.patience:
                        print(
                            f"WARNING: The number of epochs equivalent to self.patience ({self.patience}) has been reached without improvement. Training will be stopped.")
                        self.lr = self.original_lr
                        c = 0
                        loss_c = 0
                        break
                elif epoch_acc >= 75:
                    print(
                        f"WARNING: The accuracy of experience {experience.current_experience} has reached 75%. Training will be stopped.")
                    self.lr = self.original_lr
                    c = 0
                    loss_c = 0
                    break

                prev_epoch_loss = epoch_loss
                prev_epoch_acc = epoch_acc

            if EARLY_STOPPING_LOOP_5:
                if epoch_loss >= prev_epoch_loss:
                    loss_c += 1
                    if loss_c == self.patience - 1:
                        print(
                            f"lr before being increased at Experience {experience.current_experience}, Epoch {_}: {self.lr}")
                        self.lr = self.lr * self.lr_decay_factor
                        print(
                            f"lr after being increased at Experience {experience.current_experience}, Epoch {_}: {self.lr}")
                        c = 0

                if epoch_acc > prev_epoch_acc and prev_epoch_acc < acc_limit:
                    # Both metrics improved - reset patience counter
                    c = 0
                    loss_c = 0
                elif epoch_acc <= prev_epoch_acc:
                    # No improvement - increment patience counter
                    c += 1
                    print(f"WARNING: Loss and accuracy did not improve during the previous epoch.")

                    if c >= self.patience:
                        print(
                            f"WARNING: The number of epochs equivalent to self.patience ({self.patience}) has been reached without improvement. Training will be stopped.")
                        self.lr = self.original_lr
                        c = 0
                        loss_c = 0
                        break
                elif epoch_acc >= acc_limit:
                    print(
                        f"WARNING: The accuracy of experience {experience.current_experience} has reached 85%. Training will be stopped.")
                    self.lr = self.original_lr
                    c = 0
                    loss_c = 0
                    break

                prev_epoch_loss = epoch_loss
                prev_epoch_acc = epoch_acc

        # --------------------------------------------------------
        # Save teacher AFTER completing the experience
        # --------------------------------------------------------

        self.teacher = copy.deepcopy(self.model)
        print("print(self.teacher.training) -- before self.teacher.eval()", self.teacher.training)
        self.teacher.eval()
        print("print(self.teacher.training) -- after self.teacher.eval()", self.teacher.training)

        for parameter in self.teacher.parameters():
            parameter.requires_grad = False

        if EARLY_STOPPING_LOOP_4:
            self.model = saved_model
            print(
                f"Loaded saved_model to continue training the next Experience on it --- from inside train_experience()")

        # Add classes from this experience
        experience_classes = set(
            experience.dataset.targets.uniques
        )

        self.old_classes.update(experience_classes)


        self.teacher_classes.append(
            sorted(experience.dataset.targets.uniques)
        )

        print(
            f"Teacher updated. "
            f"Old classes = {self.old_classes}"
        )
        print(f"lr at Experience {experience.current_experience}: {self.lr}")


    def step_lr(self,epoch):
        """Handles step decay of learning rate."""
        factor = np.power(self.lr_decay_factor, np.floor((epoch - 1) / self.lr_decay_every))
        new_lr = self.lr * factor
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = new_lr
        print('Set lr to ', new_lr)
        return self.optimizer

    def expand_classifier(self, model: nn.Module, experience: CLExperience):
        """Expand the classifier AND expand all previous teachers."""

        experience_classes = set(experience.dataset.targets.uniques)
        self.num_new_classes = len(experience_classes - self.old_classes)

        if self.num_new_classes <= 0:
            print(f"No new classes. Classifier remains at {model.num_classes}")
            return False

        old_num_classes = model.num_classes
        new_num_classes = old_num_classes + self.num_new_classes

        print(f"Expanding classifier from {old_num_classes} to {new_num_classes} classes")

        # Expand STUDENT classifier
        device = model.linear.weight.device
        dtype = model.linear.weight.dtype

        # Build and initialise the new classifier on the CPU, then move it to the training device.
        # This way kaiming_normal_ draws from the CPU random-number generator whatever the device, so:
        #   - the new rows get the same starting values as in a CPU run, and
        #   - the CPU random stream (data shuffling, augmentation) stays in step with a CPU run.
        # Initialising directly on the GPU would draw from the GPU's separate generator instead.
        new_classifier = nn.Linear(
            in_features=int(model.in_features),
            out_features=int(new_num_classes),
            bias=True
        )

        with torch.no_grad():
            new_classifier.weight[:old_num_classes].copy_(model.linear.weight)
            new_classifier.bias[:old_num_classes].copy_(model.linear.bias)
            init.kaiming_normal_(new_classifier.weight[old_num_classes:])
            nn.init.constant_(new_classifier.bias[old_num_classes:], 0.0)

        new_classifier = new_classifier.to(device=device, dtype=dtype)

        model.linear = new_classifier
        model.num_classes = new_num_classes

        # ===== NEW: Expand SINGLE teacher to match student in SINGLE-TEACHER LwF =====
        #if self.teacher is None:
         #   return False
        if self.teacher is not None:
            old_teacher_size = self.teacher.num_classes

            if old_teacher_size >= new_num_classes:
                # Teacher is already large enough, skip
                return False

            # Was {i}, the loop variable of the main script; that name does not exist when training runs inside a function
            print(f"Expanding teacher (experience {experience.current_experience}) from {old_teacher_size} to {new_num_classes} classes")

            # Create new classifier for teacher
            teacher_new_classifier = nn.Linear(
                in_features=int(self.teacher.in_features),
                out_features=int(new_num_classes),
                bias=True
            ).to(device=device, dtype=dtype)

            with torch.no_grad():
                # Copy old teacher weights (what it learned)
                teacher_new_classifier.weight[:old_teacher_size].copy_(self.teacher.linear.weight)
                teacher_new_classifier.bias[:old_teacher_size].copy_(self.teacher.linear.bias)

                # Initialize new dimensions to 0 (teacher doesn't know about new classes)
                nn.init.constant_(teacher_new_classifier.weight[old_teacher_size:], 0.0)
                nn.init.constant_(teacher_new_classifier.bias[old_teacher_size:], 0.0)

            # Replace teacher's classifier
            self.teacher.linear = teacher_new_classifier
            self.teacher.num_classes = new_num_classes

            # Keep teacher frozen (no gradients)
            for param in self.teacher.parameters():
                param.requires_grad = False

        # Recreate optimizer with expanded student
        self.optimizer = torch.optim.SGD(
            model.parameters(),
            lr=self.lr,
            momentum=self.momentum,
            weight_decay=self.weight_decay,
        )

        print(f"Classifier and all teachers expanded successfully. New size: {new_num_classes}\n")
        return True

    @torch.no_grad()
    def eval(
            self,
            experiences: Union[TExperienceType, CLStream[TExperienceType]],
            **kwargs,
    ):
        if not self._distributed_check:
            # Checks if the strategy elements are compatible with
            # distributed training
            self._check_distributed_training_compatibility()
            self._distributed_check = True

        # eval can be called inside the train method.
        # Save the shared state here to restore before returning.
        prev_train_state = self._save_train_state()
        self.is_training = False
        self.model.eval()

        experiences_list: Iterable[TExperienceType] = (
            _experiences_parameter_as_iterable(experiences)
        )
        self.current_eval_stream = experiences_list

        self._before_eval(**kwargs)
        for self.experience in experiences_list:
            self._before_eval_exp(**kwargs)
            self.eval_experience()
            self._after_eval_exp(**kwargs)

        self._after_eval(**kwargs)
        self._eval_cleanup()

        # restore previous shared state.
        self._load_train_state(prev_train_state)

    @property
    def mb_x(self):
        """Current mini-batch input."""
        mbatch = self.mbatch
        assert mbatch is not None
        return mbatch[0]

    @property
    def mb_y(self):
        """Current mini-batch target."""
        mbatch = self.mbatch
        assert mbatch is not None
        return mbatch[1]

    @property
    def mb_task_id(self):
        """Current mini-batch task labels."""
        mbatch = self.mbatch
        assert mbatch is not None
        assert len(mbatch) >= 3, "Task label not found."
        return mbatch[-1]

    def unpack_minibatch(self):
        """Check if the current mini-batch has 3 components."""
        mbatch = self.mbatch
        assert mbatch is not None

        if isinstance(mbatch, tuple):
            mbatch = list(mbatch)
            self.mbatch = mbatch

        for i in range(len(mbatch)):
            if isinstance(mbatch[i], dict):
                # Move all tensor values in the dictionary to the specified device
                mbatch[i] = {
                    key: value.to(self.device, non_blocking=True)
                    for key, value in mbatch[i].items()
                }
            elif isinstance(mbatch[i], torch.Tensor):
                # Directly move the tensor to the specified device
                mbatch[i] = mbatch[i].to(self.device, non_blocking=True)
            else:
                # Optionally handle other cases (e.g., raise an error if unsupported types are encountered)
                raise TypeError(f"Unsupported type in batch: {type(mbatch[i])}")

    def eval_experience(self, **kwargs):
        self.eval_epoch_mine(**kwargs)

    def eval_epoch_mine(self, **kwargs):
        """Evaluation loop over the current `self.dataloader`."""

        for self.mbatch in self.dataloader:
            self.unpack_minibatch()
            targets = self.map_targets()
            self._before_eval_iteration(**kwargs)

            self._before_eval_forward(**kwargs)
            self.mb_output = self.model(self.mb_x)
            self._after_eval_forward(**kwargs)
            self.loss = self.criterion(self.mb_output,
                                       targets)


            self._after_eval_iteration(**kwargs)

    def evaluate_all_experiences(self, experience: CLExperience, eval_streams: Optional[
        Sequence[Union[TExperienceType, Iterable[TExperienceType]]]] = None):
        """Evaluate on all experiences seen so far."""
        print(f"\n{'=' * 60}")
        print(f"EVALUATING ALL EXPERIENCES UP TO {experience.current_experience}")
        print(f"{'=' * 60}\n")
        prev_train_state = self._save_train_state()
        self.is_training = False
        self.model.eval()

        current_exp_id_all_experiences = experience.current_experience

        if current_exp_id_all_experiences not in self.experience_accuracies:
            self.experience_accuracies[current_exp_id_all_experiences] = {}
            self.experience_losses[current_exp_id_all_experiences] = {}

        if eval_streams is None:
            eval_streams = [experience]

        self.is_training = False
        self.model.eval()

        for stream_idx, eval_stream in enumerate(eval_streams):
            self.is_training = False
            self.model.eval()

            if not isinstance(eval_stream, Iterable):
                eval_stream = [eval_stream]

            for exp in eval_stream:
                self.is_training = False
                self.model.eval()

                exp_id_all_experiences = exp.current_experience

                # Don't evaluate future experiences
                if exp_id_all_experiences > current_exp_id_all_experiences:
                    break

                # Prepare eval data
                eval_adapted_dataset = exp.dataset.eval()
                eval_dataloader = self.make_eval_dataloader_for_evaluate_all_experiences_and_bwt(eval_adapted_dataset,
                                                                                                 self.eval_mb_size)

                total_loss_all_experiences = 0.0
                total_correct_all_experiences = 0
                total_samples_all_experiences = 0

                self.is_training = False
                self.model.eval()
                with torch.no_grad():
                    for self.mbatch in eval_dataloader:
                        self.is_training = False
                        self.model.eval()

                        self.unpack_minibatch()
                        targets_all_experiences = self.map_targets()

                        student_logits_all_experiences = self.model(self.mb_x)
                        loss_all_experiences = self.criterion(student_logits_all_experiences, targets_all_experiences)

                        total_loss_all_experiences += loss_all_experiences.item() * targets_all_experiences.size(0)
                        predictions_all_experiences = torch.argmax(student_logits_all_experiences, dim=1)

                        predictions_all_experiences = self.map_targets_back_to_original(predictions_all_experiences)
                        targets_all_experiences = self.map_targets_back_to_original(targets_all_experiences)

                        total_correct_all_experiences += (predictions_all_experiences == targets_all_experiences).sum().item()
                        total_samples_all_experiences += targets_all_experiences.size(0)

                avg_loss_all_experiences = total_loss_all_experiences / total_samples_all_experiences if total_samples_all_experiences > 0 else 0.0
                accuracy_all_experiences = (total_correct_all_experiences / total_samples_all_experiences * 100) if total_samples_all_experiences > 0 else 0.0

                # Store results
                self.experience_accuracies[current_exp_id_all_experiences][
                    exp_id_all_experiences] = accuracy_all_experiences
                self.experience_losses[current_exp_id_all_experiences][
                    exp_id_all_experiences] = avg_loss_all_experiences

                print(
                    f"AFTER TRAINING ON Exp {current_exp_id_all_experiences}, "
                    f"performance on Exp {exp_id_all_experiences}: Loss = {avg_loss_all_experiences:.6f} | Accuracy = {accuracy_all_experiences:.2f}%"
                )

        # Compute backward transfer AFTER all evaluations
        self._compute_backward_transfer_internal()
        self._load_train_state(prev_train_state)
        self.model.train()
        print("print(self.model.training)-- evaluate_all_experiences after self.model.train() before exiting function",
              self.model.training)

    def _compute_backward_transfer_internal(self):
        """Compute and print backward transfer after evaluation."""
        print(f"\n{'=' * 80}")
        print(f"BACKWARD TRANSFER ANALYSIS")
        print(f"{'=' * 80}\n")
        print("print(self.model.training) -- _compute_backward_transfer_internal", self.model.training)

        exp_ids = sorted(self.experience_accuracies.keys())

        # Print accuracy results
        print("Accuracy Results:")
        average_accuracy_history = []  # Stores AA after each training experience SUCH THAT IT CAN BE USED TO COMPUTE AIA
        for trained_exp_id in exp_ids:
            print(f"\nAfter training Experience {trained_exp_id}:")
            average_accuracy_list = []
            accuracy_for_average = 0
            for test_exp_id in sorted(self.experience_accuracies[trained_exp_id].keys()):
                acc = self.experience_accuracies[trained_exp_id][test_exp_id]
                print(f"  - Tested on Experience {test_exp_id}: {acc:.2f}%")
                # Average Accuracy (AA)
                average_accuracy_list.append(acc)
                accuracy_for_average += acc
                average_accuracy_list_len = len(average_accuracy_list)
            average_accuracy = (accuracy_for_average / average_accuracy_list_len)
            print(f"   Average Accuracy (ACC) after training Experience {trained_exp_id}: {average_accuracy:.4f}%")
            # Store this AA for calculating AIA
            average_accuracy_history.append(average_accuracy)

            # Average Incremental Accuracy (AIA)
            average_incremental_accuracy = (sum(average_accuracy_history) / len(average_accuracy_history))
            print("   print(average_accuracy_history)", average_accuracy_history,
                  "print(sum(average_accuracy_history))", sum(average_accuracy_history),
                  "print(average_incremental_accuracy)", average_incremental_accuracy)
            print(
                f"   Average Incremental Accuracy (AIA) after training "
                f"Experience {trained_exp_id}: "
                f"{average_incremental_accuracy:.4f}%"
            )

        print("\n" + "-" * 80 + "\n")

        # Compute backward transfer for each task
        bwt_per_task = {}
        all_bwt_values = []

        for test_exp_id in range(max(exp_ids) + 1 if exp_ids else 0):
            # Find diagonal accuracy (right after training on this task)
            diagonal_acc = None
            for trained_exp_id in exp_ids:
                if trained_exp_id == test_exp_id and test_exp_id in self.experience_accuracies[trained_exp_id]:
                    diagonal_acc = self.experience_accuracies[trained_exp_id][test_exp_id]
                    break

            if diagonal_acc is None:
                continue

            # Find final accuracy (after training all subsequent tasks)
            final_acc = None
            for trained_exp_id in reversed(exp_ids):
                if trained_exp_id >= test_exp_id and test_exp_id in self.experience_accuracies[trained_exp_id]:
                    final_acc = self.experience_accuracies[trained_exp_id][test_exp_id]
                    break

            if final_acc is not None:
                bwt = final_acc - diagonal_acc
                bwt_per_task[test_exp_id] = bwt
                all_bwt_values.append(bwt)

                print(
                    f"Experience {test_exp_id}:\n"
                    f"  Accuracy on Exp {test_exp_id} right after training on Exp {test_exp_id} = {diagonal_acc:.2f}%\n"
                    f"  Accuracy on Exp {test_exp_id} after training on Exp {trained_exp_id} = {final_acc:.2f}%\n"
                    f"  BWT = {bwt:+.2f}%\n"
                )

        if all_bwt_values:
            mean_bwt = sum(all_bwt_values) / len(all_bwt_values)
            print(f"Mean Backward Transfer (BWT): {mean_bwt:+.2f}%")
            print(f"  Positive BWT = improvement on old tasks (good)")
            print(f"  Negative BWT = forgetting on old tasks (bad)")
            print(f"  BWT ≈ 0 = stable performance (ideal)")

        print("=" * 80 + "\n")

        return bwt_per_task

    def evaluate_epoch(self, epoch, experience: CLExperience, eval_streams: Optional[
        Sequence[Union[TExperienceType, Iterable[TExperienceType]]]] = None):
        """Evaluate on all experiences seen so far."""
        print(f"\n{'...' * 60}")
        print(f"EVALUATING Epoch {epoch} OF Experience {experience.current_experience}")
        prev_train_state = self._save_train_state()
        self.is_training = False
        self.model.eval()

        current_exp_id_epoch = experience.current_experience

        if eval_streams is None:
            eval_streams = [experience]

        self.is_training = False
        self.model.eval()
        print("print(self.model.training) -- evaluate_epoch after self.model.eval()", self.model.training)

        for stream_idx, eval_stream in enumerate(eval_streams):
            self.is_training = False
            self.model.eval()

            if not isinstance(eval_stream, Iterable):
                eval_stream = [eval_stream]

            for exp in eval_stream:
                self.is_training = False
                self.model.eval()

                exp_id_epoch = exp.current_experience

                # Don't evaluate future experiences
                if exp_id_epoch != current_exp_id_epoch:
                    break

                # Prepare eval data
                eval_adapted_dataset = exp.dataset.eval()
                eval_dataloader = self.make_eval_dataloader_for_evaluate_all_experiences_and_bwt(eval_adapted_dataset,
                                                                                                 self.eval_mb_size)

                total_loss_epoch = 0.0
                total_correct_epoch = 0
                total_samples_epoch = 0

                self.is_training = False
                self.model.eval()
                with torch.no_grad():
                    for self.mbatch in eval_dataloader:
                        self.is_training = False
                        self.model.eval()

                        self.unpack_minibatch()
                        targets_epoch = self.map_targets()

                        student_logits_epoch = self.model(self.mb_x)
                        loss_epoch = self.criterion(student_logits_epoch, targets_epoch)

                        total_loss_epoch += loss_epoch.item() * targets_epoch.size(0)
                        predictions_epoch = torch.argmax(student_logits_epoch, dim=1)
                        total_correct_epoch += (predictions_epoch == targets_epoch).sum().item()
                        total_samples_epoch += targets_epoch.size(0)

                avg_loss_epoch = total_loss_epoch / total_samples_epoch if total_samples_epoch > 0 else 0.0
                accuracy_epoch = (total_correct_epoch / total_samples_epoch * 100) if total_samples_epoch > 0 else 0.0

                print(
                    f"Experience {current_exp_id_epoch}, "
                    f"Epoch {epoch}: Loss = {avg_loss_epoch:.6f} | Accuracy = {accuracy_epoch:.2f}%"
                    f"\n{'...' * 60}\n"
                )

        self._load_train_state(prev_train_state)
        self.model.train()
        return avg_loss_epoch, accuracy_epoch

    def evaluate_single_experience(self, experience: CLExperience, eval_streams: Optional[
        Sequence[Union[TExperienceType, Iterable[TExperienceType]]]] = None):
        """Evaluate on all experiences seen so far."""
        print(f"\n{'...' * 60}")
        print(f"EVALUATING Experience {experience.current_experience}")
        prev_train_state = self._save_train_state()
        self.is_training = False
        self.model.eval()

        current_exp_id_single_exp = experience.current_experience

        if eval_streams is None:
            eval_streams = [experience]

        self.is_training = False
        self.model.eval()
        print("print(self.model.training) -- evaluate_single_experience after self.model.eval()", self.model.training)

        for stream_idx, eval_stream in enumerate(eval_streams):
            self.is_training = False
            self.model.eval()

            if not isinstance(eval_stream, Iterable):
                eval_stream = [eval_stream]

            for exp in eval_stream:
                self.is_training = False
                self.model.eval()

                exp_id_single_exp = exp.current_experience

                # Don't evaluate future experiences
                if exp_id_single_exp != current_exp_id_single_exp:
                    break

                # Prepare eval data
                eval_adapted_dataset = exp.dataset.eval()
                eval_dataloader = self.make_eval_dataloader_for_evaluate_all_experiences_and_bwt(eval_adapted_dataset,
                                                                                                 self.eval_mb_size)

                total_loss_single_exp = 0.0
                total_correct_single_exp = 0
                total_samples_single_exp = 0

                self.is_training = False
                self.model.eval()
                with torch.no_grad():
                    for self.mbatch in eval_dataloader:
                        self.is_training = False
                        self.model.eval()

                        self.unpack_minibatch()
                        targets_single_exp = self.map_targets()

                        student_logits_single_exp = self.model(self.mb_x)
                        loss_single_exp = self.criterion(student_logits_single_exp, targets_single_exp)

                        total_loss_single_exp += loss_single_exp.item() * targets_single_exp.size(0)
                        predictions_single_exp = torch.argmax(student_logits_single_exp, dim=1)
                        total_correct_single_exp += (predictions_single_exp == targets_single_exp).sum().item()
                        total_samples_single_exp += targets_single_exp.size(0)

                avg_loss_single_exp = total_loss_single_exp / total_samples_single_exp if total_samples_single_exp > 0 else 0.0
                accuracy_single_exp = (
                            total_correct_single_exp / total_samples_single_exp * 100) if total_samples_single_exp > 0 else 0.0

                print(
                    f"Experience {current_exp_id_single_exp}, "
                    f"Loss = {avg_loss_single_exp:.6f} | Accuracy = {accuracy_single_exp:.2f}%"
                    f"\n{'...' * 60}\n"
                )
        self._load_train_state(prev_train_state)
        self.model.train()

    def make_eval_dataloader_for_evaluate_all_experiences_and_bwt(self,
                                                                  eval_adapted_dataset: Optional[Dataset],
                                                                  batch_size: int,
                                                                  num_workers=0,
                                                                  shuffle=False,
                                                                  pin_memory=None,
                                                                  persistent_workers=False,
                                                                  drop_last=False,
                                                                  **kwargs
                                                                  ):
        assert eval_adapted_dataset is not None
        eval_dataloader = DataLoader(eval_adapted_dataset,
                                     batch_size=self.eval_mb_size,
                                     num_workers=num_workers,
                                     shuffle=shuffle,
                                     pin_memory=pin_memory,
                                     persistent_workers=persistent_workers,
                                     drop_last=drop_last, )
        return eval_dataloader

    def map_targets(self):
        # .tolist() copies the labels from the GPU once per batch. Calling .item() on each label made the CPU
        # wait for the GPU once per sample. Same mapping as before.
        targets_tensor = torch.tensor([class_to_idx_new[int(fine_label)] for fine_label in self.mb_y.tolist()],
                                      device=self.mb_y.device,
                                      dtype=torch.long
                                      )
        return targets_tensor

    def map_targets_back_to_original(self, targets_tensor):

        original_targets_tensor = torch.tensor(
            [
                new_to_original[int(element)] for element in targets_tensor.tolist()
            ],
            device=self.mb_y.device,
            dtype=torch.long
        )

        return original_targets_tensor

    def evaluate_all_experiences_post_training(self, eval_streams: Optional[
        Sequence[Union[TExperienceType, Iterable[TExperienceType]]]] = None):
        """Evaluate on all experiences seen so far."""
        print(f"\n{'=' * 60}")
        print(f"EVALUATING ALL EXPERIENCES")
        print(f"{'=' * 60}\n")

        self.is_training = False
        self.model.eval()
        print("print(self.model.training) -- evaluate_all_experiences_post_training after self.model.eval()",
              self.model.training)

        for stream_idx, eval_stream in enumerate(eval_streams):
            if not isinstance(eval_stream, Iterable):
                eval_stream = [eval_stream]

            for exp in eval_stream:
                exp_id_all_experiences_post_training = exp.current_experience

                # Prepare eval data
                eval_adapted_dataset = exp.dataset.eval()
                eval_dataloader = self.make_eval_dataloader_for_evaluate_all_experiences_and_bwt(eval_adapted_dataset,
                                                                                                 self.eval_mb_size)

                total_loss_all_experiences_post_training = 0.0
                total_correct_all_experiences_post_training = 0
                total_samples_all_experiences_post_training = 0

                with torch.no_grad():
                    for self.mbatch in eval_dataloader:
                        self.unpack_minibatch()
                        targets_all_experiences_post_training = self.map_targets()

                        student_logits_all_experiences_post_training = self.model(self.mb_x)
                        loss_all_experiences_post_training = self.criterion(
                            student_logits_all_experiences_post_training, targets_all_experiences_post_training)

                        total_loss_all_experiences_post_training += loss_all_experiences_post_training.item() * targets_all_experiences_post_training.size(
                            0)
                        predictions_all_experiences = torch.argmax(student_logits_all_experiences_post_training, dim=1)
                        total_correct_all_experiences_post_training += (
                                    predictions_all_experiences == targets_all_experiences_post_training).sum().item()
                        total_samples_all_experiences_post_training += targets_all_experiences_post_training.size(0)

                avg_loss_all_experiences_post_training = total_loss_all_experiences_post_training / total_samples_all_experiences_post_training if total_samples_all_experiences_post_training > 0 else 0.0
                accuracy_all_experiences_post_training = (
                            total_correct_all_experiences_post_training / total_samples_all_experiences_post_training * 100) if total_samples_all_experiences_post_training > 0 else 0.0

                print(
                    f"Performance on Exp {exp_id_all_experiences_post_training}: Loss = {avg_loss_all_experiences_post_training:.6f} | Accuracy = {accuracy_all_experiences_post_training:.2f}%"
                )


# =====================================================================================================================
# HYPERPARAMETER SEARCH
#
# How the search works (same approach as Global_model_BatchLearning_BASELINE.py):
#   1. Optuna (TPE sampler) proposes a configuration: the training settings (lr, momentum, weight decay, batch size,
#      train_epochs, patience, temperature, alpha) and the LwF switches (freezing strategy, ft_shared_after,
#      freeze_onwards, DIFFERENCE_CE_DIST, acc_limit).
#   2. A fresh model (same seed every run) is trained on experiences 0, 1 and 2, like the original loop.
#   3. After each experience the model is scored on the VALIDATION experiences seen so far. The run's score is the
#      average validation accuracy over experiences 0-2 after training experience 2 (final ACC).
#      Clearly unpromising runs are stopped early (pruned) after experience 1.
#   4. The best run's three models and metadata are saved to the same re-running_experiments_specialised_models_BASELINE/ paths as
#      before. The test stream is never used, so the test results you report later stay unbiased.
# Run 0 always uses the previous settings (FREEZING_ORIGINAL, lr 0.001, batch 128, 66 epochs, ...), so the selected
# model is never worse on validation than those settings.
#
# Progress is stored in re-running_experiments_specialised_models_BASELINE/hpo_lwf_baseline/lwf_baseline_hpo.db, so re-running the
# script resumes the search and adds more runs. Delete the hpo_lwf_baseline folder to start again from scratch.
#
# Command-line options (all optional):  --trials 30
# =====================================================================================================================
import argparse
import csv
import json
import shutil
import time
from statistics import mean

OUTPUT_DIR = Path("re-running_experiments_specialised_models_BASELINE")
HPO_DIR = OUTPUT_DIR / "hpo_lwf_baseline"
STUDY_NAME = "lwf_baseline_global_hpo"
STUDY_STORAGE = f"sqlite:///{(HPO_DIR / 'lwf_baseline_hpo.db').as_posix()}"
BEST_DIR = HPO_DIR / "best_run"  # models of the best run so far
NUM_TRAINED_EXPERIENCES = 3  # the original loop trains experiences 0, 1 and 2, and stops at experience 3

DEFAULT_N_TRIALS = 30  # runs per session (added to any already in the study)
PRUNER_STARTUP_TRIALS = 5  # runs that always finish before pruning starts
PRUNER_WARMUP_STEPS = 1  # a run can be pruned after experience 1 at the earliest (experience 0 says little)
LR_DECAY_FACTOR = 0.1  # not tuned: the decay in train_experience changes self.lr, not the optimizer's learning rate
EVAL_MB_SIZE = 128  # evaluation only, same as before

FREEZING_FLAGS = [
    "FREEZING_ORIGINAL",
    "FREEZING_ORIGINAL_BUT_INDEPENDENT_CONDITION_FOR_SHARED_LAYERS_AND_OLD_ROWS",
    "FREEZING_ORIGINAL_BUT_FROM_EXPERIENCE_2_ONWARDS",
    "FREEZING_ORIGINAL_BUT_FROM_EXPERIENCE_2_ONWARDS_AND_INDEPENDENT_CONDITION_FOR_SHARED_LAYERS_AND_OLD_ROWS",
    "FREEZING_SHARED_LAYERS_AFTER_EPOCH_SURPASSES_ft_shared_after_AND_INDEPENDENT_OLD_ROWS",
    "FREEZING_SHARED_LAYERS_AND_OLD_ROWS_AFTER_EPOCH_SURPASSES_ft_shared_after",
]
NO_FREEZING = "NO_FREEZING"  # all FREEZING_* flags False: plain LwF
FREEZING_STRATEGIES = FREEZING_FLAGS + [NO_FREEZING]
STRATEGIES_USING_FREEZE_ONWARDS = [  # the only strategies that read freeze_onwards
    "FREEZING_ORIGINAL_BUT_FROM_EXPERIENCE_2_ONWARDS",
    "FREEZING_ORIGINAL_BUT_FROM_EXPERIENCE_2_ONWARDS_AND_INDEPENDENT_CONDITION_FOR_SHARED_LAYERS_AND_OLD_ROWS",
]
ACC_LIMITS = [70, 75, 80, 85, 90]
DEFAULT_FREEZE_ONWARDS = 2  # value set for strategies that never read freeze_onwards
DEFAULT_FT_SHARED_AFTER = 65  # value set for NO_FREEZING, which never reads it

# The configuration this script used before the search was added. It runs first.
ORIGINAL_CONFIG = {
    "freezing_strategy": "FREEZING_ORIGINAL",
    "difference_ce_dist": False,
    "acc_limit": 85,
    "lr": 0.001,
    "momentum": 0.9,
    "weight_decay": 5e-4,
    "train_mb_size": 128,
    "train_epochs": 66,
    "patience": 3,
    "temperature": 2.0,
    "alpha": 1.0,
    "ft_shared_after": 65,
}

MODEL_FILES = [  # (model file, metadata file) after experiences 0, 1, 2: same names as the original script
    ("Experience_0_TEST2_lwf_baseline_global_model.pt", "Experience_0_TEST2_lwf_baseline_global_metadata.pkl"),
    ("Experience_1_TEST2_lwf_baseline_global_model.pt", "Experience_1_TEST2_lwf_baseline_global_metadata.pkl"),
    ("lwf_baseline_global_model.pt", "lwf_baseline_global_metadata.pkl"),
]


# =====================================================================================================================
# SEARCH SPACE
# =====================================================================================================================
def suggest_config(trial):
    """Ranges include the previous values (see ORIGINAL_CONFIG)."""
    config = {
        "freezing_strategy": trial.suggest_categorical("freezing_strategy", FREEZING_STRATEGIES),
        "difference_ce_dist": trial.suggest_categorical("difference_ce_dist", [True, False]),
        "acc_limit": trial.suggest_categorical("acc_limit", ACC_LIMITS),
        "lr": trial.suggest_float("lr", 1e-4, 1e-1, log=True),
        "momentum": trial.suggest_float("momentum", 0.8, 0.99),
        "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True),
        "train_mb_size": trial.suggest_categorical("train_mb_size", [32, 64, 128, 256]),
        "train_epochs": trial.suggest_int("train_epochs", 10, 70),
        "patience": trial.suggest_int("patience", 2, 8),
        "temperature": trial.suggest_float("temperature", 1.0, 4.0),
        "alpha": trial.suggest_float("alpha", 0.25, 4.0, log=True),
    }
    # Only sampled when the chosen strategy uses them
    if config["freezing_strategy"] != NO_FREEZING:
        config["ft_shared_after"] = trial.suggest_int("ft_shared_after", 0, 70)
    else:
        config["ft_shared_after"] = DEFAULT_FT_SHARED_AFTER
    if config["freezing_strategy"] in STRATEGIES_USING_FREEZE_ONWARDS:
        config["freeze_onwards"] = trial.suggest_categorical("freeze_onwards", [0, 1, 2])
    return config


def apply_switches(config):
    """Set the module-level switches that LwFBaseline reads: the freezing flags, DIFFERENCE_CE_DIST, freeze_onwards
    and acc_limit. Exactly one freezing flag is switched on (none for NO_FREEZING)."""
    module_globals = globals()
    for flag in FREEZING_FLAGS:
        module_globals[flag] = (flag == config["freezing_strategy"])
    module_globals["DIFFERENCE_CE_DIST"] = config["difference_ce_dist"]
    module_globals["freeze_onwards"] = config.get("freeze_onwards", DEFAULT_FREEZE_ONWARDS)
    module_globals["acc_limit"] = config["acc_limit"]


def state_dict_on_cpu(model):
    """CPU copy of the weights, so the saved .pt files load on any machine."""
    return {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}


# =====================================================================================================================
# ONE RUN: train experiences 0-2 with one configuration and score it on the validation stream
# =====================================================================================================================
@torch.no_grad()
def validation_accuracies(model, up_to_experience):
    """Accuracy (%) on each validation experience 0..up_to_experience, counted like evaluate_all_experiences."""
    cpu_rng_state = torch.get_rng_state()  # this extra evaluation must not shift the random numbers training uses
    was_training = model.training
    model.eval()
    accuracies = []
    for j in range(up_to_experience + 1):
        loader = DataLoader(global_model_lwf_baseline_val_stream_class_il[j].dataset.eval(),
                            batch_size=EVAL_MB_SIZE, shuffle=False)
        correct = 0
        total = 0
        for batch in loader:
            images = batch[0].to(DEVICE, non_blocking=True)
            targets = torch.tensor([class_to_idx_new[int(label)] for label in batch[1].tolist()], dtype=torch.long)
            predictions = model(images).argmax(1).cpu()
            correct += (predictions == targets).sum().item()
            total += targets.numel()
        accuracies.append(100.0 * correct / total)
    model.train(was_training)
    torch.set_rng_state(cpu_rng_state)
    return accuracies


def summarise_accuracies(acc_matrix):
    """acc_matrix[k] = validation accuracies on experiences 0..k after training experience k."""
    final_row = acc_matrix[-1]
    last = len(acc_matrix) - 1
    return {
        "final_acc": mean(final_row),
        "aia": mean(mean(row) for row in acc_matrix),
        # Same definition as _compute_backward_transfer_internal (the last experience counts with BWT 0)
        "bwt": mean(final_row[j] - acc_matrix[j][j] for j in range(last + 1)),
        "acc_matrix": acc_matrix,
    }


def run_lwf_baseline(config, trial=None):
    """Train a fresh model on experiences 0, 1, 2 with one configuration.

    Returns (scores, checkpoints): scores from summarise_accuracies, and for each experience the
    (state_dict, metadata) pair in the same form the original script saved. If an Optuna trial is passed, the
    validation ACC after each experience is reported so the pruner can stop unpromising runs.
    """
    apply_switches(config)

    # Same seed for every run: same starting weights and data order, so runs differ only in their settings
    set_seed()
    RNGManager.set_random_seeds(SEED)
    model = ResNet20_DynamicModel(num_classes=0)

    lwf_baseline = LwFBaseline(model=model, device=DEVICE,
                               lr=config["lr"], momentum=config["momentum"], weight_decay=config["weight_decay"],
                               lr_decay_factor=LR_DECAY_FACTOR,
                               temperature=config["temperature"], alpha=config["alpha"],
                               train_mb_size=config["train_mb_size"], train_epochs=config["train_epochs"],
                               eval_mb_size=EVAL_MB_SIZE,
                               patience=config["patience"], ft_shared_after=config["ft_shared_after"],
                               # Same evaluator as before, without the progress-bar logger (output only)
                               evaluator=EvaluationPlugin(loss_metrics(experience=True, stream=True),
                                                          loggers=[], collect_all=True),
                               eval_every=1, )

    seen_experiences = []
    seen_experiences_val = []
    acc_matrix = []
    checkpoints = []
    try:
        for experience in global_model_lwf_baseline_train_stream_class_il:
            i = experience.current_experience
            if i >= NUM_TRAINED_EXPERIENCES:
                break
            print(f"[HPO] Experience {i}: classes {experience.classes_in_this_experience}")
            seen_experiences.append(experience)
            seen_experiences_val.append(global_model_lwf_baseline_val_stream_class_il[i])
            lwf_baseline.train(experience, [seen_experiences, seen_experiences_val])

            acc_matrix.append(validation_accuracies(lwf_baseline.model, i))
            checkpoints.append((state_dict_on_cpu(lwf_baseline.model), {
                'class_to_idx_new': class_to_idx_new,
                'new_to_original': new_to_original_creation(),
                'num_subset_classes': len(lwf_baseline.old_classes),
                'feature_dim': lwf_baseline.model.linear.weight.shape[1],
                'subset_name': 'global_model_lwf_baseline_train_subset'
            }))
            acc_so_far = mean(acc_matrix[-1])
            print(f"[HPO] After experience {i}: validation accuracy per experience "
                  f"{[round(a, 2) for a in acc_matrix[-1]]}, average {acc_so_far:.2f}%")

            if trial is not None:
                trial.report(acc_so_far, step=i)
                if trial.should_prune():
                    print(f"[HPO] Run {trial.number} pruned after experience {i}.")
                    raise optuna.TrialPruned()
    finally:
        del lwf_baseline, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return summarise_accuracies(acc_matrix), checkpoints


# =====================================================================================================================
# OPTUNA OBJECTIVE AND KEEPING THE BEST RUN
# =====================================================================================================================
def save_best_checkpoints(checkpoints, trial_number, config, scores):
    BEST_DIR.mkdir(parents=True, exist_ok=True)
    for (state_dict, metadata), (model_file, metadata_file) in zip(checkpoints, MODEL_FILES):
        torch.save(state_dict, BEST_DIR / model_file)
        with open(BEST_DIR / metadata_file, "wb") as f:
            pickle.dump(metadata, f)
    info = {"trial": trial_number, "config": config,
            **{k: scores[k] for k in ("final_acc", "aia", "bwt", "acc_matrix")}}
    with open(BEST_DIR / "info.json", "w") as f:  # written last: marks the folder as complete
        json.dump(info, f, indent=2)


def objective(trial):
    config = suggest_config(trial)
    print(f"\n{'#' * 120}\n[HPO] Run {trial.number}: {config}\n{'#' * 120}")
    start = time.time()

    scores, checkpoints = run_lwf_baseline(config, trial=trial)

    minutes = (time.time() - start) / 60
    trial.set_user_attr("config", config)
    trial.set_user_attr("minutes", round(minutes, 2))
    for name in ("final_acc", "aia", "bwt", "acc_matrix"):
        trial.set_user_attr(name, scores[name])

    # Keep the best run's models so the winner never has to be retrained
    try:
        best_so_far = trial.study.best_value
    except ValueError:  # no finished runs yet
        best_so_far = float("-inf")
    if scores["final_acc"] > best_so_far:
        save_best_checkpoints(checkpoints, trial.number, config, scores)
        print(f"[HPO] Run {trial.number} is the best so far. Models saved to {BEST_DIR}")
    print(f"[HPO] Run {trial.number} finished in {minutes:.1f} min: final ACC {scores['final_acc']:.2f}% | "
          f"AIA {scores['aia']:.2f}% | BWT {scores['bwt']:+.2f}%")
    return scores["final_acc"]


def mark_interrupted_runs_failed(study):
    """Runs still marked RUNNING come from an interrupted session; mark them failed so the results stay clean."""
    for trial in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
        study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
        print(f"[HPO] Run {trial.number} was interrupted last time; marked as failed.")


def export_all_runs(study):
    """Every run's settings and scores, for your write-up."""
    fields = list(ORIGINAL_CONFIG) + ["freeze_onwards"]
    with open(HPO_DIR / "all_runs.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "state", "final_acc", "aia", "bwt", "val_acc_exp0", "val_acc_exp1", "val_acc_exp2",
                         "experiences_run", "minutes"] + fields)
        for t in study.trials:
            config = t.user_attrs.get("config") or {**t.params}
            final_row = list((t.user_attrs.get("acc_matrix") or [[]])[-1]) + [""] * 3
            writer.writerow([t.number, t.state.name, t.user_attrs.get("final_acc", ""), t.user_attrs.get("aia", ""),
                             t.user_attrs.get("bwt", "")] + final_row[:3] +
                            [len(t.intermediate_values), t.user_attrs.get("minutes", "")] +
                            [config.get(k, "") for k in fields])
    with open(HPO_DIR / "all_runs.json", "w") as f:
        json.dump([{"number": t.number, "state": t.state.name, "final_acc": t.value, "params": t.params,
                    "experiences_run": len(t.intermediate_values), **t.user_attrs} for t in study.trials], f, indent=2)
    print(f"✓ Saved every run's settings and scores to {HPO_DIR / 'all_runs.csv'} (and .json)")


def publish_best(study):
    """Copy the best run's models and metadata to the paths the original script saved to."""
    best_trial = study.best_trial
    info_path = BEST_DIR / "info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    if info.get("trial") != best_trial.number:
        # Can happen if a session was interrupted right after saving. Same seed, so retraining gives the same model.
        print("[HPO] The saved models are not from the best finished run; retraining that run to recreate them.")
        scores, checkpoints = run_lwf_baseline(best_trial.user_attrs["config"])
        save_best_checkpoints(checkpoints, best_trial.number, best_trial.user_attrs["config"], scores)
        info = json.loads(info_path.read_text())

    for model_file, metadata_file in MODEL_FILES:
        shutil.copy2(BEST_DIR / model_file, OUTPUT_DIR / model_file)
        shutil.copy2(BEST_DIR / metadata_file, OUTPUT_DIR / metadata_file)
    shutil.copy2(info_path, HPO_DIR / "best_config.json")
    print(f"✓ Saved the best run's models and metadata to {OUTPUT_DIR}/ (same file names as before), "
          f"its settings to {HPO_DIR / 'best_config.json'}")


def parse_args():
    parser = argparse.ArgumentParser(description="Hyperparameter search for the global LwF baseline.")
    parser.add_argument("--trials", type=int, default=DEFAULT_N_TRIALS,
                        help="Runs in this session (added to any already in the study).")
    args, _unknown = parser.parse_known_args()  # tolerate extra args from IDEs / notebooks
    return args


if __name__ == "__main__":
    try:
        import optuna  # imported here so other scripts can import this file without needing Optuna
    except ImportError as err:
        raise ImportError("The hyperparameter search needs Optuna. Install it with: pip install optuna") from err

    # ------------------------------------------------------------------ fixed switches (not searched)
    MATCH_AUTHOR_DISTILL = True
    MATCH_AUTHOR_LOSS = True

    EARLY_STOPPING_LOOP_1 = False
    EARLY_STOPPING_LOOP_2 = False
    EARLY_STOPPING_LOOP_3 = False
    EARLY_STOPPING_LOOP_4 = False
    EARLY_STOPPING_LOOP_FORMERLY_5_BUT_CHANGED_TO_CONDITIONS_THAT_RESULT_IN_WORSE_EARLY_STOPPING_LOGIC = False
    EARLY_STOPPING_LOOP_5 = True  # the loop that uses acc_limit

    VERBOSE = False

    # ------------------------------------------------------------------ searched switches
    # These are your previous values; the search overwrites them for every run (see apply_switches).
    acc_limit = 85
    freeze_onwards = 2
    DIFFERENCE_CE_DIST = False

    FREEZING_ORIGINAL = True
    FREEZING_ORIGINAL_BUT_INDEPENDENT_CONDITION_FOR_SHARED_LAYERS_AND_OLD_ROWS = False
    FREEZING_ORIGINAL_BUT_FROM_EXPERIENCE_2_ONWARDS = False
    FREEZING_ORIGINAL_BUT_FROM_EXPERIENCE_2_ONWARDS_AND_INDEPENDENT_CONDITION_FOR_SHARED_LAYERS_AND_OLD_ROWS = False
    FREEZING_SHARED_LAYERS_AFTER_EPOCH_SURPASSES_ft_shared_after_AND_INDEPENDENT_OLD_ROWS = False
    FREEZING_SHARED_LAYERS_AND_OLD_ROWS_AFTER_EPOCH_SURPASSES_ft_shared_after = False

    print(f"MATCH_AUTHOR_DISTILL = {MATCH_AUTHOR_DISTILL}, MATCH_AUTHOR_LOSS = {MATCH_AUTHOR_LOSS}, VERBOSE = {VERBOSE}")

    args = parse_args()
    HPO_DIR.mkdir(parents=True, exist_ok=True)

    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=STUDY_STORAGE,
        load_if_exists=True,  # re-running resumes the same search
        direction="maximize",  # maximise final validation ACC
        sampler=optuna.samplers.TPESampler(seed=SEED),
        # Lenient pruning: a run is stopped only if it is in the bottom 25% of runs after the same experience
        pruner=optuna.pruners.PercentilePruner(25.0, n_startup_trials=PRUNER_STARTUP_TRIALS,
                                               n_warmup_steps=PRUNER_WARMUP_STEPS),
    )
    mark_interrupted_runs_failed(study)
    if len(study.trials) == 0:
        if BEST_DIR.exists():
            shutil.rmtree(BEST_DIR)  # models left from a search whose database was deleted
        study.enqueue_trial(ORIGINAL_CONFIG)  # the original settings are always run 0
    else:
        # When resuming, offset the sampler seed so it does not re-propose the configurations it tried last time
        study.sampler = optuna.samplers.TPESampler(seed=SEED + len(study.trials))
        print(f"[HPO] Resuming study '{STUDY_NAME}' with {len(study.trials)} existing runs.")

    study.optimize(objective, n_trials=args.trials, gc_after_trial=True)

    # ------------------------------------------------------------------ results
    completed = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
    pruned = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.PRUNED,))
    best_trial = study.best_trial

    print(f"\n{'#' * 120}")
    print(f"Search finished: {len(completed)} completed, {len(pruned)} pruned, {len(study.trials)} total runs.")
    print(f"Best run: #{best_trial.number} | final ACC {best_trial.value:.2f}% | AIA {best_trial.user_attrs['aia']:.2f}% "
          f"| BWT {best_trial.user_attrs['bwt']:+.2f}% (validation)")
    print(f"  validation accuracy after each experience: {best_trial.user_attrs['acc_matrix']}")
    print("Best settings:")
    for name, value in best_trial.user_attrs["config"].items():
        print(f"    {name}: {value}")
    try:
        print("Importance of each setting (how much it moved final validation ACC):")
        for name, importance in optuna.importance.get_param_importances(study).items():
            print(f"    {name}: {importance:.3f}")
    except Exception as exc:  # needs enough finished runs; informational only
        print(f"    (not available: {exc})")
    print(f"{'#' * 120}\n")

    export_all_runs(study)
    publish_best(study)
    print('Training completed WITH LwFBaseline')
