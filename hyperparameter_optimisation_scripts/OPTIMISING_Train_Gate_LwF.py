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
#from ResNet20_DynamicModel_OutputLayer import ResNet20_DynamicModel_OutputLayer

set_seed()  # supposedly ensuring seed in split_validation_class_balanced since this method does not have a seed parameter when split_validation_class_balanced is used and instead pulls from the PyTorch Global Number Generator
from Config_Jetson import set_device

DEVICE = set_device()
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
from typing import Callable, Sequence, Union, List, Dict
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
    "\n\n\n################################ HERE BEGINS OPTIMISING_Train_Gate_LwF.py ################################ \n\n\n")

# Fixed expert ordering -- used by the lookup, training, and forward()
EXPERT_ORDER = ["outdoors", "nature", "people", "objects_and_vehicles"]
NUM_EXPERTS = len(EXPERT_ORDER)

# GATE: the gating network (as in train_and_save_gating_network). Its outputs are the NUM_EXPERTS experts, which are the
# same in every experience, so its classifier is never expanded.
gate = ResNet20_DynamicModel(num_classes=NUM_EXPERTS)
#GATE_DROPOUT=0.3
#gate = ResNet20_DynamicModel_OutputLayer(num_classes=NUM_EXPERTS, dropout_p=GATE_DROPOUT)

from training_scripts.Train_ResNet20_Outdoors_LwF import avl_train

avl_train_outdoors = avl_train
from training_scripts.Train_ResNet20_Nature_LwF import avl_train

avl_train_nature = avl_train
from training_scripts.Train_ResNet20_People_LwF import avl_train

avl_train_people = avl_train
from training_scripts.Train_ResNet20_Objects_and_Vehicles_LwF import avl_train

avl_train_objects_and_vehicles = avl_train

print("len(avl_train_outdoors)", len(avl_train_outdoors))
count_el = 0
if DEBUG:
    for i in avl_train_outdoors.targets:
        print("Index:", count_el, "|| for i in avl_train_outdoors.targets:", i)
        count_el += 1

count_el = 0
outdoors_avalanche_dataset_train = AvalancheDataset([avl_train_outdoors], indices=[i for i in range(2400)])
if DEBUG:
    for i in outdoors_avalanche_dataset_train.targets:
        print("Index:", count_el, "|| for i in outdoors_avalanche_dataset_train.targets:", i)
        count_el += 1

print("len(avl_train_nature)", len(avl_train_nature))
count_el = 0
if DEBUG:
    for i in avl_train_nature.targets:
        print("Index:", count_el, "|| for i in avl_train_nature.targets:", i)
        count_el += 1

count_el = 0
nature_avalanche_dataset_train = AvalancheDataset([avl_train_nature], indices=[i for i in range(3600)])
if DEBUG:
    for i in nature_avalanche_dataset_train.targets:
        print("Index:", count_el, "|| for i in nature_avalanche_dataset_train.targets:", i)
        count_el += 1

print("len(avl_train_people)", len(avl_train_people))
count_el = 0
if DEBUG:
    for i in avl_train_people.targets:
        print("Index:", count_el, "|| for i in avl_train_people.targets:", i)
        count_el += 1

count_el = 0
people_avalanche_dataset_train = AvalancheDataset([avl_train_people])  # ,indices=[i for i in range(1200)])
if DEBUG:
    for i in people_avalanche_dataset_train.targets:
        print("Index:", count_el, "|| for i in people_avalanche_dataset_train.targets:", i)
        count_el += 1

print("len(avl_train_objects_and_vehicles)", len(avl_train_objects_and_vehicles))
count_el = 0
if DEBUG:
    for i in avl_train_objects_and_vehicles.targets:
        print("Index:", count_el, "|| for i in avl_train_objects_and_vehicles.targets:", i)
        count_el += 1

count_el = 0
objects_and_vehicles_avalanche_dataset_train = AvalancheDataset([avl_train_objects_and_vehicles])
if DEBUG:
    for i in objects_and_vehicles_avalanche_dataset_train.targets:
        print("Index:", count_el, "|| for i in objects_and_vehicles_avalanche_dataset_train.targets:", i)
        count_el += 1

count_el = 0
lwf_gate_avalanche_dataset_train = AvalancheDataset(
    [outdoors_avalanche_dataset_train, nature_avalanche_dataset_train, people_avalanche_dataset_train,
     objects_and_vehicles_avalanche_dataset_train])
if DEBUG:
    for i in lwf_gate_avalanche_dataset_train.targets:
        print("Index:", count_el, "|| for i in lwf_gate_avalanche_dataset_train.targets:", i)
        count_el += 1

count_el = 0
if DEBUG:
    for i in lwf_gate_avalanche_dataset_train.coarse_label:
        print("Index:", count_el, "|| for i in lwf_gate_avalanche_dataset_train.coarse_label:", i)
        count_el += 1

avl_train = make_avalanche_dataset(lwf_gate_avalanche_dataset_train)

from training_scripts.Train_ResNet20_Outdoors_LwF import avl_val

avl_val_outdoors = avl_val
from training_scripts.Train_ResNet20_Nature_LwF import avl_val

avl_val_nature = avl_val
from training_scripts.Train_ResNet20_People_LwF import avl_val

avl_val_people = avl_val
from training_scripts.Train_ResNet20_Objects_and_Vehicles_LwF import avl_val

avl_val_objects_and_vehicles = avl_val

print("len(avl_val_outdoors)", len(avl_val_outdoors))
count_el = 0
if DEBUG:
    for i in avl_val_outdoors.targets:
        print("Index:", count_el, "|| for i in avl_val_outdoors.targets:", i)
        count_el += 1

count_el = 0
outdoors_avalanche_dataset_val = AvalancheDataset([avl_val_outdoors], indices=[i for i in range(600)])
if DEBUG:
    for i in outdoors_avalanche_dataset_val.targets:
        print("Index:", count_el, "|| for i in outdoors_avalanche_dataset_val.targets:", i)
        count_el += 1

print("len(avl_val_nature)", len(avl_val_nature))
count_el = 0
if DEBUG:
    for i in avl_val_nature.targets:
        print("Index:", count_el, "|| for i in avl_val_nature.targets:", i)
        count_el += 1

count_el = 0
nature_avalanche_dataset_val = AvalancheDataset([avl_val_nature], indices=[i for i in range(900)])
if DEBUG:
    for i in nature_avalanche_dataset_val.targets:
        print("Index:", count_el, "|| for i in nature_avalanche_dataset_val.targets:", i)
        count_el += 1

print("len(avl_val_people)", len(avl_val_people))
count_el = 0
if DEBUG:
    for i in avl_val_people.targets:
        print("Index:", count_el, "|| for i in avl_val_people.targets:", i)
        count_el += 1

count_el = 0
people_avalanche_dataset_val = AvalancheDataset([avl_val_people])  # ,indices=[i for i in range(300)])
if DEBUG:
    for i in people_avalanche_dataset_val.targets:
        print("Index:", count_el, "|| for i in people_avalanche_dataset_val.targets:", i)
        count_el += 1

print("len(avl_val_objects_and_vehicles)", len(avl_val_objects_and_vehicles))
count_el = 0
if DEBUG:
    for i in avl_val_objects_and_vehicles.targets:
        print("Index:", count_el, "|| for i in avl_val_objects_and_vehicles.targets:", i)
        count_el += 1

count_el = 0
objects_and_vehicles_avalanche_dataset_val = AvalancheDataset([avl_val_objects_and_vehicles])
if DEBUG:
    for i in objects_and_vehicles_avalanche_dataset_val.targets:
        print("Index:", count_el, "|| for i in objects_and_vehicles_avalanche_dataset_val.targets:", i)
        count_el += 1

count_el = 0
lwf_gate_avalanche_dataset_val = AvalancheDataset(
    [outdoors_avalanche_dataset_val, nature_avalanche_dataset_val, people_avalanche_dataset_val,
     objects_and_vehicles_avalanche_dataset_val])
if DEBUG:
    for i in lwf_gate_avalanche_dataset_val.targets:
        print("Index:", count_el, "|| for i in lwf_gate_avalanche_dataset_val.targets:", i)
        count_el += 1

count_el = 0
if DEBUG:
    for i in lwf_gate_avalanche_dataset_val.coarse_label:
        print("Index:", count_el, "|| for i in lwf_gate_avalanche_dataset_val.coarse_label:", i)
        count_el += 1

avl_val = make_avalanche_dataset(lwf_gate_avalanche_dataset_val)

from training_scripts.Train_ResNet20_Outdoors_LwF import avl_test

avl_test_outdoors = avl_test
from training_scripts.Train_ResNet20_Nature_LwF import avl_test

avl_test_nature = avl_test
from training_scripts.Train_ResNet20_People_LwF import avl_test

avl_test_people = avl_test
from training_scripts.Train_ResNet20_Objects_and_Vehicles_LwF import avl_test

avl_test_objects_and_vehicles = avl_test

from itertools import chain

print("len(avl_test_outdoors)", len(avl_test_outdoors))
count_el = 0
if DEBUG:
    for i in avl_test_outdoors.targets:
        print("Index:", count_el, "|| for i in avl_test_outdoors.targets:", i)
        count_el += 1

count_el = 0
# outdoors: new_to_original: {0: 12, 1: 17, 2: 23, 3: 33, 4: 37, 5: 49, 6: 60, 7: 68, 8: 71, 9: 76}
outdoors_avalanche_dataset_test = AvalancheDataset([avl_test_outdoors], indices=[i for i in
                                                                                 chain(range(200, 300), range(800, 900),
                                                                                       range(900, 1000),
                                                                                       range(400, 500), range(100, 200),
                                                                                       range(600, 700))])
if DEBUG:
    for i in outdoors_avalanche_dataset_test.targets:
        print("Index:", count_el, "|| for i in outdoors_avalanche_dataset_test.targets:", i)
        count_el += 1

print("len(avl_test_nature)", len(avl_test_nature))
count_el = 0
if DEBUG:
    for i in avl_test_nature.targets:
        print("Index:", count_el, "|| for i in avl_test_nature.targets:", i)
        count_el += 1

count_el = 0
# nature new_to_original: {0: 0, 1: 47, 2: 51, 3: 52, 4: 53, 5: 54, 6: 56, 7: 57, 8: 59}
# [i for i in chain(range(1400, 1500), range(800, 900), range(600, 700), range(900, 1000), range(400, 500), range(700, 800), range(0, 100), range(1100, 1200))]
nature_avalanche_dataset_test = AvalancheDataset([avl_test_nature], indices=[i for i in
                                                                             chain(range(1400, 1500), range(800, 900),
                                                                                   range(600, 700), range(900, 1000),
                                                                                   range(100, 200), range(400, 500),
                                                                                   range(700, 800), range(0, 100),
                                                                                   range(1100,
                                                                                         1200))])  # ,indices=[i for i in range(900)])
if DEBUG:
    for i in nature_avalanche_dataset_test.targets:
        print("Index:", count_el, "|| for i in nature_avalanche_dataset_test.targets:", i)
        count_el += 1

print("len(avl_test_people)", len(avl_test_people))
count_el = 0
if DEBUG:
    for i in avl_test_people.targets:
        print("Index:", count_el, "|| for i in avl_test_people.targets:", i)
        count_el += 1

count_el = 0
# people new_to_original: {0: 2, 1: 11, 2: 35, 3: 46, 4: 98}
people_avalanche_dataset_test = AvalancheDataset([avl_test_people], indices=[i for i in chain(range(0, 100),  # 2
                                                                                              range(400, 500),  # 11
                                                                                              range(200, 300),  # 35
                                                                                              range(100, 200),  # 46
                                                                                              range(300, 400),  # 98
                                                                                              )])  # ,indices=[i for i in range(900)])
if DEBUG:
    for i in people_avalanche_dataset_test.targets:
        print("Index:", count_el, "|| for i in people_avalanche_dataset_test.targets:", i)
        count_el += 1

print("len(avl_test_objects_and_vehicles)", len(avl_test_objects_and_vehicles))
count_el = 0
# new_to_original: {5, 8, 9, 10, 13, 16, 20, 22, 25, 28, 39, 40, 41, 48, 58, 61, 69, 81, 84, 85, 86, 87, 89, 90, 94}
if DEBUG:
    for i in avl_test_objects_and_vehicles.targets:
        print("Index:", count_el, "|| for i in avl_test_objects_and_vehicles.targets:", i)
        count_el += 1

count_el = 0
objects_and_vehicles_avalanche_dataset_test = AvalancheDataset(
    [avl_test_objects_and_vehicles],
    indices=[
        i for i in chain(
            range(200, 300),  # 5
            range(2000, 2100),  # 8
            range(1400, 1500),  # 9
            range(300, 400),  # 10
            range(500, 600),  # 13
            range(0, 100),  # 16
            range(1300, 1400),  # 20
            range(1700, 1800),  # 22
            range(400, 500),  # 25
            range(2200, 2300),  # 28
            range(2100, 2200),  # 39
            range(900, 1000),  # 40
            range(600, 700),  # 41
            range(800, 900),  # 48
            range(100, 200),  # 58
            range(1100, 1200),  # 61
            range(1200, 1300),  # 69
            range(1600, 1700),  # 81
            range(1800, 1900),  # 84
            range(700, 800),  # 85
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
        print("Index:", count_el, "|| for i in objects_and_vehicles_avalanche_dataset_test.targets:", i)
        count_el += 1

count_el = 0
lwf_gate_avalanche_dataset_test = AvalancheDataset(
    [outdoors_avalanche_dataset_test, nature_avalanche_dataset_test, people_avalanche_dataset_test,
     objects_and_vehicles_avalanche_dataset_test])

if DEBUG:
    for i in lwf_gate_avalanche_dataset_test.targets:
        print("Index:", count_el, "|| for i in lwf_gate_avalanche_dataset_test.targets:", i)
        count_el += 1

count_el = 0
if DEBUG:
    for i in lwf_gate_avalanche_dataset_test.coarse_label:
        print("Index:", count_el, "|| for i in lwf_gate_avalanche_dataset_test.coarse_label:", i)
        count_el += 1

avl_test = make_avalanche_dataset(lwf_gate_avalanche_dataset_test)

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
    data_attributes=[DataAttribute(lwf_gate_avalanche_dataset_train.coarse_label, "coarse_label"),
                     DataAttribute(lwf_gate_avalanche_dataset_train.targets, "targets")],
)
avl_val = ClassificationDataset(
    [avl_val],
    data_attributes=[DataAttribute(lwf_gate_avalanche_dataset_val.coarse_label, "coarse_label"),
                     DataAttribute(lwf_gate_avalanche_dataset_val.targets, "targets")],
)
avl_test = ClassificationDataset(
    [avl_test],
    data_attributes=[DataAttribute(lwf_gate_avalanche_dataset_test.coarse_label, "coarse_label"),
                     DataAttribute(lwf_gate_avalanche_dataset_test.targets, "targets")],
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
    "Print len(avl_train.targets.uniques) to know the NUMBER OF FINE CLASSES within the specialised_models_superclasses group of which the specialised subset (e.g. lwf_gate_train_subset) that is avl_train is composed:",
    len(avl_train.targets.uniques))  # print number of classes
print(
    "IMPORTANT! Print sorted(avl_train.targets.uniques) AS THIS WILL BE THE OBJECT PASSED TO class_order IN class_incremental_benchmark TO AVOID/AS A WORK-AROUND TO THE num_classes BUG IN THE LIBRARY CODE, since by provideing a class_order, 'class_order = torch.randperm(num_classes).tolist()' within 'if class_order is None:' IS AVOIDED!",
    sorted(avl_train.targets.uniques))  # print class_order

class_order = [12, 17, 0, 47, 51, 2, 11, 5, 8, 9, 10, 13, 16, 20, 22, 23, 33, 52, 53, 54, 35, 46, 25, 28, 39, 40, 41,
               48, 58, 61, 37, 49, 56, 57, 59, 69, 81, 84, 85, 86, 87, 89, 90, 94, 98]

lwf_gate_benchmark = class_incremental_benchmark(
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

for i, exp in enumerate(lwf_gate_benchmark.train_stream):
    print("print(i, exp.classes_in_this_experience -- lwf_gate_benchmark)", i,
          exp.classes_in_this_experience)

print("Print lwf_gate_benchmark:", lwf_gate_benchmark)
print('Print lwf_gate_benchmark.streams["train"]',
      lwf_gate_benchmark.streams["train"])
print('Print lwf_gate_benchmark.streams["valid"]',
      lwf_gate_benchmark.streams["valid"])

# IMPORTANT!!!!! This time, we do want to keep these as streams and NOT to further divide each stream into its composing experiences. This time,
# since class_incremental_benchmark is actually being used to create a CLScenario for use in training in a class-IL manner, and NOT as functionality
# for splitting the dataset into specialised model subsets (as we did previously in Load_Cifar100_v7.py, when class_incremental_benchmark was used
# last), we want to keep the stream objects intact without breaking them apart into its composing experience objects, as the experience objects are
# to be managed by the Avalanche training functionality/training loop to ensure the specialised model is trained in a class_IL manner with each
# experience being used for a subsequent incremental training round.
lwf_gate_train_stream_class_il = lwf_gate_benchmark.streams["train"]
lwf_gate_val_stream_class_il = lwf_gate_benchmark.streams["valid"]
lwf_gate_test_stream_class_il = lwf_gate_benchmark.streams["test"]

if DEBUG:
    for i, exp in enumerate(lwf_gate_train_stream_class_il):
        print("print(i, exp.classes_in_this_experience -- lwf_gate_train_stream_class_il)", i,
              exp.classes_in_this_experience)

    for i, exp in enumerate(lwf_gate_val_stream_class_il):
        print("print(i, exp.classes_in_this_experience -- lwf_gate_val_stream_class_il)", i,
              exp.classes_in_this_experience)

    print(
        "type(lwf_gate_train_stream_class_il -- OBJECT THROUGH WHICH TRAINING LOOP IS CURRENTLY ITERATING)",
        type(lwf_gate_train_stream_class_il))
    print(
        "type(lwf_gate_train_stream_class_il.exps_iter -- OBJECT THROUGH WHICH TRAINING LOOP HAS BEEN SET TO ITERATE THROUGH IN THE PAST FOR TESTING EFFECTS)",
        type(lwf_gate_train_stream_class_il.exps_iter))
    print(
        'type(lwf_gate_benchmark.train_stream -- OBJECT THROUGH WHICH TRAINING LOOP HAS BEEN SET TO ITERATE THROUGH IN THE PAST FOR TESTING EFFECTS',
        type(lwf_gate_benchmark.train_stream),
        'ALSOOOOOO, benchmark.train_stream KNOWN TO BE EQUAL TO benchmark.streams["train"]); CHECK TO VERIFY')
    print("type(lwf_gate_train_stream_class_il.exps_iter[0])",
          type(lwf_gate_train_stream_class_il.exps_iter[0]))

# ===================== GATE: functions from Train_Gate.py (unchanged) =====================
# Classifier Remapping
original_to_aggregated_dict = {12: 0, 17: 1, 23: 2, 33: 3, 37: 4, 49: 5,  # OUTDOORS
                               0: 6, 47: 7, 51: 8, 52: 9, 53: 10, 54: 11, 56: 12, 57: 13, 59: 14,  # NATURE
                               2: 15, 11: 16, 35: 17, 46: 18, 98: 19,  # PEOPLE
                               5: 20, 8: 21, 9: 22, 10: 23, 13: 24,
                               16: 25, 20: 26, 22: 27, 25: 28, 28: 29,
                               39: 30, 40: 31, 41: 32, 48: 33, 58: 34,
                               61: 35, 69: 36,  # OBJECTS_AND_VEHICLES
                               81: 37, 84: 38, 85: 39, 86: 40, 87: 41,
                               89: 42, 90: 43, 94: 44}  # OBJECTS_AND_VEHICLES


def build_local_to_global_indices(
        model_name,
        new_to_original,
        num_subset_classes,
        original_to_aggregated_dict,
):
    """
    Convert:

        local specialist classifier index
                ↓
        original CIFAR-100 label
                ↓
        global 45-class index

    Returns:
        LongTensor of shape [num_subset_classes]

    Example:
        result[0] = global class position for local classifier row 0
    """

    # Normalise metadata keys/values in case pickle contains
    # numpy ints, strings, etc.
    new_to_original = {
        int(local_idx): int(cifar_idx)
        for local_idx, cifar_idx in new_to_original.items()
    }

    local_to_global = []

    print(f"\n===== {model_name.upper()} MAPPING =====")

    for local_idx in range(num_subset_classes):

        if local_idx not in new_to_original:
            raise RuntimeError(
                f"{model_name}: local classifier row "
                f"{local_idx} is missing from new_to_original"
            )

        # local specialist index -> CIFAR-100 class
        cifar_class = new_to_original[local_idx]

        if cifar_class not in original_to_aggregated_dict:
            raise RuntimeError(
                f"{model_name}: CIFAR class {cifar_class} "
                "is not present in the global 45-class mapping"
            )

        # CIFAR-100 class -> global 0..44 index
        global_idx = original_to_aggregated_dict[cifar_class]

        local_to_global.append(global_idx)

        print(
            f"local {local_idx:2d}"
            f" -> CIFAR {cifar_class:2d}"
            f" -> GLOBAL {global_idx:2d}"
        )

        local_to_global_tensor = torch.tensor(
            local_to_global,
            dtype=torch.long)

        print("local_to_global_tensor", local_to_global_tensor)

    return local_to_global_tensor


def validate_global_class_coverage(
        local_to_global_indices,
        num_global_classes,  # =45,
):
    all_indices = torch.cat(
        list(local_to_global_indices.values())
    )
    print("print(all_indices)", all_indices)
    unique_indices = torch.unique(all_indices)
    print("print(unique_indices)", unique_indices)

    print("\nAll assigned global indices:")
    print(all_indices.tolist())

    if len(all_indices) != num_global_classes:
        raise RuntimeError(
            f"Expected {num_global_classes} classifier "
            f"positions, but found {len(all_indices)}"
        )

    unique_indices = torch.unique(all_indices)

    if len(unique_indices) != num_global_classes:
        raise RuntimeError(
            "Duplicate global class positions detected. "
            "Two specialists appear to own the same "
            "global classifier position."
        )


def resolve_model_path(model_dir, model_name):
    candidates = [f"{model_dir}{model_name}_model.pt",
                  f"{model_dir}final_{model_name}_model.pt"]
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"None of these exist: {candidates}")


def mappings_metadata(  # def FORMERLY_aggregate_models_all_layers_with_feature_averaging(
        model_names: list,
        model_dir: Path,
        device: str = 'cuda:0'
) -> Dict:  # nn.Module:
    print("\n" + "=" * 80)
    print("COMPLETE MODEL AGGREGATION - ALL LAYERS WITH FEATURE AVERAGING")
    print("=" * 80 + "\n")

    model_dir = f"./re-running_experiments_specialised_models/"
    models = {}
    mappings = {}
    num_subset_classes = {}

    # Load all models and their mappings
    print("Step 1: Loading specialized models...")
    local_to_global_indices = {}
    classifier_size_experience = 0
    for model_name in model_names:
        try:
            # state_dict = torch.load(f"{model_dir}final_{model_name}_model.pt", map_location=device)
            # print("Model:", f"{model_dir}final_{model_name}_model.pt")

            resolve_model_path(model_dir, model_name)
            # inside load_baselines:
            state_dict = torch.load(resolve_model_path(model_dir, model_name),
                                    map_location='cpu')  # device) #mappings_metadata loads every expert’s full state_dict onto cuda:0 just to read linear.weight.shape. Use map_location="cpu" there.

            # Determine number of classes from classifier weight shape
            classifier_size = state_dict['linear.weight'].shape[0]
            print(f"classifier_size for {model_name}", classifier_size)
            classifier_size_experience += classifier_size
            print(f"classifier_size_experience for {model_name}", classifier_size_experience)
            # model = ResNet20_DynamicModel(num_classes=classifier_size)
            # model.load_state_dict(state_dict)
            # models[model_name] = model

            # Load mapping
            with open(f"{model_dir}{model_name}_metadata.pkl", 'rb') as f:
                metadata = pickle.load(f)
            mappings[model_name] = metadata['new_to_original']
            num_subset_classes[model_name] = metadata['num_subset_classes']

            local_to_global_indices[model_name] = (
                build_local_to_global_indices(
                    model_name=model_name,
                    new_to_original=mappings[model_name],
                    num_subset_classes=num_subset_classes[
                        model_name
                    ],
                    original_to_aggregated_dict=(
                        original_to_aggregated_dict
                    ),
                )
            )
        except Exception as e:
            print(f"  ✗ Failed to load {model_name}: {e}")
            raise

        print(f"  ✓ Loaded {model_name}")
        print(f"    - Classifier size: {classifier_size}")
        print(f"    - CIFAR classes: {sorted(mappings[model_name].values())}")

    validate_global_class_coverage(
        local_to_global_indices,
        num_global_classes=classifier_size_experience,  # 45,
    )

    return mappings


def build_cifar_to_global_lookup(
        original_to_aggregated_dict,
        num_cifar_classes=100,
):
    lookup = torch.full(
        (num_cifar_classes,),
        -1,
        dtype=torch.long,
    )

    for cifar_class, global_idx in (
            original_to_aggregated_dict.items()
    ):
        lookup[cifar_class] = global_idx

    return lookup


# To which expert does each CIFAR class belong mapping for creating the ground truth for the gating network
def build_cifar_to_expert_lookup(
        mappings: dict,
        expert_order: list = EXPERT_ORDER,
        num_cifar_classes: int = 100,
) -> torch.Tensor:
    lookup = torch.full((num_cifar_classes,), -1, dtype=torch.long)
    for expert_id, model_name in enumerate(expert_order):
        for local_idx, cifar_class in mappings[model_name].items():
            lookup[int(cifar_class)] = expert_id
    return lookup


# ===================== GATE: LwFBaseline adapted to train the gating network =====================
class LwFGate(SupervisedTemplate):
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
            label_smoothing: float = 0.0,  # GATE: from train_gating_network
            lr_schedule: str = "constant",  # GATE: from train_gating_network ("constant" or "cosine")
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

        # GATE: as in train_gating_network
        self.label_smoothing = label_smoothing
        self.lr_schedule = lr_schedule
        self.scheduler = None
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        # GATE: CIFAR class -> expert id; set from the main loop for every experience (build_cifar_to_expert_lookup)
        self.cifar_to_expert_lookup = None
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
            # GATE: no classifier expansion (the gate always has NUM_EXPERTS outputs, so the teacher and the student
            # always have the same outputs). Instead, as in train_gating_network, a new optimizer, criterion and
            # scheduler are created for every experience, from this experience's lr / momentum / weight_decay /
            # label_smoothing / lr_schedule / train_epochs.
            self.optimizer = torch.optim.SGD(
                self.model.parameters(), lr=self.lr, momentum=self.momentum, weight_decay=self.weight_decay
            )
            #self.criterion = nn.CrossEntropyLoss(label_smoothing=self.label_smoothing)
            # Expert weights from this experience's training data: count how many samples belong to each expert
            expert_labels = self.cifar_to_expert_lookup[
                torch.as_tensor(list(self.experience.dataset.targets), device=self.cifar_to_expert_lookup.device)]
            expert_labels = expert_labels[expert_labels >= 0]
            counts = torch.bincount(expert_labels, minlength=NUM_EXPERTS).float()
            present = counts > 0
            expert_weights = torch.zeros(NUM_EXPERTS, device=self.device)
            expert_weights[present] = (counts[present].sum() / (present.sum() * counts[present])) ** EXPERT_WEIGHT_BETA
            print(f"Experience {self.experience.current_experience}: expert counts = {counts.tolist()}, "
                  f"expert weights = {expert_weights.tolist()}")
            self.criterion = nn.CrossEntropyLoss(weight=expert_weights, label_smoothing=self.label_smoothing)



            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer,
                                                                        T_max=self.train_epochs) if self.lr_schedule == "cosine" else None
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

                    # NOT CALLED IN BEST PERFORMING VERSION self.difference_ce_dist(ce_loss, dist_loss, experience, mode="difference_ce_dist_0", threshold=0.1, verbose=True)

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

                # NOT CALLED IN BEST PERFORMING VERSION self.apply_freezing(_, experience.current_experience, ft_shared_after=self.ft_shared_after,  ft_shared_after_classifier=_, condition="standard", freeze_onwards=0)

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

            # GATE: as in train_gating_network
            if self.scheduler is not None:
                self.scheduler.step()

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

        # --------------------------------------------------------
        # Save teacher AFTER completing the experience
        # --------------------------------------------------------

        self.teacher = copy.deepcopy(self.model)
        print("print(self.teacher.training) -- before self.teacher.eval()", self.teacher.training)
        self.teacher.eval()
        print("print(self.teacher.training) -- after self.teacher.eval()", self.teacher.training)

        for parameter in self.teacher.parameters():
            parameter.requires_grad = False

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

    def step_lr(self, epoch):
        """Handles step decay of learning rate."""
        factor = np.power(self.lr_decay_factor, np.floor((epoch - 1) / self.lr_decay_every))
        new_lr = self.lr * factor
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = new_lr
        print('Set lr to ', new_lr)
        return self.optimizer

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
                        # GATE: predictions and targets are expert ids, so no mapping back to CIFAR classes

                        total_correct_all_experiences += (
                                    predictions_all_experiences == targets_all_experiences).sum().item()
                        total_samples_all_experiences += targets_all_experiences.size(0)

                avg_loss_all_experiences = total_loss_all_experiences / total_samples_all_experiences if total_samples_all_experiences > 0 else 0.0
                accuracy_all_experiences = (
                            total_correct_all_experiences / total_samples_all_experiences * 100) if total_samples_all_experiences > 0 else 0.0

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
        # GATE: the gate's ground truth is the expert that owns each sample's CIFAR class (as in train_gating_network).
        # Used by training and by every evaluation function, so they all measure routing accuracy.
        expert_targets = self.cifar_to_expert_lookup[self.mb_y]
        if (expert_targets < 0).any():
            bad = self.mb_y[expert_targets < 0].unique().tolist()
            raise RuntimeError(
                f"train_gating_network: CIFAR classes {bad} are not "
                f"owned by any expert in {EXPERT_ORDER} -- check "
                f"build_cifar_to_expert_lookup / your loaders."
            )
        return expert_targets

    def map_targets_back_to_original(self, targets_tensor):

        original_targets_tensor = torch.tensor(
            [
                new_to_original[int(element.item())] for element in targets_tensor
            ],
            device=self.mb_y.device,
            dtype=torch.long
        )

        return original_targets_tensor

    def apply_freezing(
        self,
        epoch,
        current_experience: int,
        ft_shared_after,
        ft_shared_after_classifier, # ft_shared_after_classifier=ft_shared_after is original/shared condition. ft_shared_after_classifier=_ is independent condition, rows never unfrozen
        condition="standard",
        freeze_onwards=0,
        independent_old_rows:bool=False):
        # FREEZING_ORIGINAL: self.apply_freezing(_, experience.current_experience, ft_shared_after=ft_shared_after, ft_shared_after_classifier=ft_shared_after, condition="standard", freeze_onwards=0, independent_old_rows=False)
        # FREEZING_ORIGINAL_BUT_INDEPENDENT_CONDITION_FOR_SHARED_LAYERS_AND_OLD_ROWS: self.apply_freezing(_, experience.current_experience, ft_shared_after=ft_shared_after, ft_shared_after_classifier=_, condition="standard", freeze_onwards=0, independent_old_rows=True)
        # FREEZING_ORIGINAL_BUT_FROM_EXPERIENCE_2_ONWARDS: self.apply_freezing(_, experience.current_experience, ft_shared_after=ft_shared_after, ft_shared_after_classifier=ft_shared_after, condition="standard", freeze_onwards=2, independent_old_rows=False)
        # FREEZING_ORIGINAL_BUT_FROM_EXPERIENCE_2_ONWARDS_AND_INDEPENDENT_CONDITION_FOR_SHARED_LAYERS_AND_OLD_ROWS: self.apply_freezing(_, experience.current_experience, ft_shared_after=ft_shared_after, ft_shared_after_classifier=_, condition="standard", freeze_onwards=2, independent_old_rows=True)
        # FREEZING_SHARED_LAYERS_AFTER_EPOCH_SURPASSES_ft_shared_after_AND_INDEPENDENT_OLD_ROWS:  self.apply_freezing(_, experience.current_experience, ft_shared_after=ft_shared_after, ft_shared_after_classifier=_, condition="surpasses", freeze_onwards=0, independent_old_rows=True)
        # FREEZING_SHARED_LAYERS_AND_OLD_ROWS_AFTER_EPOCH_SURPASSES_ft_shared_after: self.apply_freezing(_, experience.current_experience, ft_shared_after=ft_shared_after, ft_shared_after_classifier=ft_shared_after, condition="surpasses", freeze_onwards=0, independent_old_rows=False)
        if condition == "standard":
            ft_shared_condition = (epoch <= ft_shared_after)
            #if ft_shared_after_classifier is not None:
            ft_shared_condition_classifier = (epoch <= ft_shared_after_classifier)
        elif condition == "surpasses":
            ft_shared_condition = (epoch >= ft_shared_after)
            #if ft_shared_after_classifier is not None:
            ft_shared_condition_classifier = (epoch >= ft_shared_after_classifier)
        else:
            raise ValueError(f"Unknown condition: {condition!r}")

        if (self.teacher is not None) and ft_shared_condition and current_experience>=freeze_onwards:
            # Freeze shared layers
            for module in self.model.modules():

                if isinstance(module, (nn.Conv2d, nn.Linear)):

                    if module is not self.model.linear:

                        if module.weight.grad is not None:
                            module.weight.grad.zero_()

                        if module.bias is not None:
                            if module.bias.grad is not None:
                                module.bias.grad.zero_()

        if independent_old_rows or ((self.teacher is not None) and ft_shared_condition_classifier and current_experience>=freeze_onwards):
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
        return self.model

    def difference_ce_dist(self, ce_loss, dist_loss, experience, mode="difference_ce_dist_0", threshold=0.1, verbose=True):
        ce, dist = ce_loss.item(), dist_loss.item()
        diff = ce - dist
        if diff <= threshold:
            return

        if mode == "difference_ce_dist":
            self.alpha = self.original_alpha + diff
            rule = "original_alpha + diff"
        elif mode == "difference_ce_dist_0":
            self.alpha = ce / dist
            rule = "ce_loss / dist_loss"
        else:
            raise ValueError(f"Unknown mode: {mode!r}")

        if verbose:
            weighted_dist = self.alpha * dist
            print(f"diff (ce_loss - dist_loss) = {diff}\n"
                  f"self.alpha = {rule} = {self.alpha} "
                  f"(increase of {self.alpha - self.original_alpha} over original_alpha)\n"
                  f"self.alpha * dist_loss = {weighted_dist}\n"
                  f"Effective CE - weighted distillation loss (experience {experience.current_experience}): "
                  f"{ce - weighted_dist}\n")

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
# How the search works (same approach as OPTIMISING_Train_ResNet20_<name>_LwF_v2.py, applied to the gating network):
#   1. Optuna (TPE sampler) proposes a configuration:
#        - per experience, the gate hyperparameters Train_Gate_LwF.py sets before each experience (gate_experiences):
#          train_epochs, lr, momentum, weight_decay, label_smoothing and lr_schedule (train_epochs_exp0, lr_exp0, ...);
#        - shared by all experiences: batch size (train_mb_size), temperature, alpha and EXPERT_WEIGHT_BETA.
#      Each experience's values are searched independently (as in the v2 specialist searches, not with fixed ratios as
#      in v3): the current values come from three separate gate searches, one per experience, so the ratios between
#      them mean nothing, and momentum could not keep its ratios without going above 1.
#   2. A fresh gate (same seed every run) is trained with LwF on experiences 0, 1 and 2, like the original loop. As
#      there, the routing ground truth of each experience comes from that experience's specialists (mappings_metadata +
#      build_cifar_to_expert_lookup). It only depends on which classes each specialist owns, not on their weights.
#   3. After each experience the gate's ROUTING accuracy (share of samples sent to the expert that owns their class) is
#      measured on the VALIDATION experiences seen so far. Runs in the bottom 25% of the finished runs' balance (see 4.)
#      after experience 1 are stopped early (pruned).
#   4. The best run is the one with the best STABILITY-PLASTICITY BALANCE, not the highest ACC:
#        balance = harmonic mean of the validation routing accuracies on experiences 0, 1 and 2 after experience 2.
#      A run only counts as a potential best run if its final validation routing ACC (average over experiences 0-2)
#      reaches the ACC floor. With ACC_FLOOR = None (default), the floor is the final validation routing ACC of run 0,
#      i.e. of your current settings. So the best gate is at least as good as the current one on both counts: its
#      average routing ACC is not lower (the floor) and its balance is not lower (run 0 is one of the candidates).
#      The best run's three gates are kept in final_specialised_models/hpo_gate_lwf_balance_v25thNov/best_run (nothing
#      is copied to final_specialised_models/). The test stream is never used, so the test results you report later
#      stay unbiased.
# Run 0 always uses the current settings of Train_Gate_LwF.py (gate_experiences, batch 32, T 2.0, alpha 1.0,
# EXPERT_WEIGHT_BETA 0.5), so they are always among the candidates.
#
# Progress is stored in final_specialised_models/hpo_gate_lwf_balance_v25thNov/gate_lwf_balance_hpo_v25thNov.db.
# Re-running the script resumes the search and adds more runs. Delete the hpo_gate_lwf_balance_v25thNov folder to start
# this search again from scratch. There is no earlier LwF gate search, so nothing is carried over.
#
# Command-line options (all optional):  --trials 30
# =====================================================================================================================
import argparse
import csv
import json
import shutil
import time
from statistics import harmonic_mean, mean

import numpy as np  # used by the pruner

OUTPUT_DIR = Path("re-running_experiments_specialised_models")
HPO_DIR = OUTPUT_DIR / "hpo_gate_lwf_balance_v25thNov"
STUDY_NAME = "gate_lwf_balance_hpo_v25thNov"
STUDY_STORAGE = f"sqlite:///{(HPO_DIR / 'gate_lwf_balance_hpo_v25thNov.db').as_posix()}"
# (%) final validation routing ACC a run must reach to count as a potential best run. None = the final validation
# routing ACC of run 0 (your current settings), stored in the study when run 0 finishes, so resumed sessions use the
# same floor. A number fixes the floor instead. Keep the same value for the whole study: each run's score is computed
# with the floor in force when it finished.
ACC_FLOOR = None
BEST_DIR = HPO_DIR / "best_run"  # gates of the best run so far
NUM_TRAINED_EXPERIENCES = 3  # the original loop trains experiences 0, 1 and 2, and stops at experience 3

DEFAULT_N_TRIALS = 150  # runs per session (added to any already in the study)
PRUNER_BOTTOM_PERCENT = 25.0  # a run is pruned if it is in the bottom 25% of finished runs after the same experience
PRUNER_STARTUP_TRIALS = 5  # runs that always finish before pruning starts
PRUNER_WARMUP_STEPS = 1  # a run can be pruned after experience 1 at the earliest (experience 0 says little)
LR_DECAY_FACTOR = 0.1  # not tuned: LwFGate never calls step_lr (the schedule is lr_schedule)
EVAL_MB_SIZE = 32  # evaluation only, same as before
PATIENCE = 5  # not tuned: LwFGate has no early stopping, same value as before
FT_SHARED_AFTER = 0  # not tuned: LwFGate freezes nothing, same value as before
LR_SCHEDULES = ["constant", "cosine"]  # the two schedules LwFGate.train supports

# The specialists that give each experience's routing ground truth: the model_names of gate_experiences in
# Train_Gate_LwF.py (read from final_specialised_models/ by mappings_metadata)
EXPERT_MODEL_NAMES = [
    ['Experience_0_outdoors', 'Experience_0_nature', 'Experience_0_people', 'Experience_0_objects_and_vehicles'],
    ['Experience_1_outdoors', 'Experience_1_nature', 'Experience_1_people', 'Experience_1_objects_and_vehicles'],
    ['final_outdoors', 'final_nature', 'final_people', 'final_objects_and_vehicles'],
]

# The configuration Train_Gate_LwF.py uses (gate_experiences and the LwFGate arguments). It runs first.
ORIGINAL_CONFIG = {
    "train_epochs_exp0": 33,
    "lr_exp0": 0.08364424411668171,
    "momentum_exp0": 0.83266715255933,
    "weight_decay_exp0": 5.0707887549305055e-05,
    "label_smoothing_exp0": 0.18850190415093798,
    "lr_schedule_exp0": "cosine",
    "train_epochs_exp1": 30,
    "lr_exp1": 0.025378334237538804,
    "momentum_exp1": 0.9644749939006887,
    "weight_decay_exp1": 6.110432851118497e-05,
    "label_smoothing_exp1": 0.051516813900220206,
    "lr_schedule_exp1": "constant",
    "train_epochs_exp2": 17,
    "lr_exp2": 0.04178652279553046,
    "momentum_exp2": 0.8444505087967513,
    "weight_decay_exp2": 0.00021935698764074437,
    "label_smoothing_exp2": 0.14030088003822905,
    "lr_schedule_exp2": "cosine",
    "train_mb_size": 32,
    "temperature": 2.0,
    "alpha": 1.0,
    "expert_weight_beta": 0.5,  # EXPERT_WEIGHT_BETA
}

GATE_FILES = [  # gate after experiences 0, 1, 2: same names as the original script
    "gate_lwf_experience_0.pt",
    "gate_lwf_experience_1.pt",
    "gate_lwf_final_experience.pt",
]


# =====================================================================================================================
# SEARCH SPACE
# =====================================================================================================================
def is_original_config(config):
    return config is not None and all(config.get(k) == v for k, v in ORIGINAL_CONFIG.items())


def suggest_config(trial):
    """Ranges include the current values (see ORIGINAL_CONFIG)."""
    config = {}
    # Per experience, as in the original loop (gate_experiences), each experience's values searched independently
    for i in range(NUM_TRAINED_EXPERIENCES):
        config[f"train_epochs_exp{i}"] = trial.suggest_int(f"train_epochs_exp{i}", 5, 40)
        config[f"lr_exp{i}"] = trial.suggest_float(f"lr_exp{i}", 1e-3, 2e-1, log=True)
        config[f"momentum_exp{i}"] = trial.suggest_float(f"momentum_exp{i}", 0.8, 0.99)
        config[f"weight_decay_exp{i}"] = trial.suggest_float(f"weight_decay_exp{i}", 1e-5, 1e-3, log=True)
        config[f"label_smoothing_exp{i}"] = trial.suggest_float(f"label_smoothing_exp{i}", 0.0, 0.25)
        config[f"lr_schedule_exp{i}"] = trial.suggest_categorical(f"lr_schedule_exp{i}", LR_SCHEDULES)
    # Shared by all experiences
    config["train_mb_size"] = trial.suggest_categorical("train_mb_size", [32, 64, 128, 256])
    config["temperature"] = trial.suggest_float("temperature", 1.0, 4.0)
    config["alpha"] = trial.suggest_float("alpha", 0.25, 4.0, log=True)
    # Weight of each expert in the CE loss: 0 = unweighted, 0.5 = softened, 1 = full inverse frequency
    config["expert_weight_beta"] = trial.suggest_float("expert_weight_beta", 0.0, 1.0)
    return config


def apply_switches(config):
    """Set the module-level setting that LwFGate.train reads: EXPERT_WEIGHT_BETA (expert weights of the CE loss)."""
    globals()["EXPERT_WEIGHT_BETA"] = config["expert_weight_beta"]


_expert_lookups = {}


def expert_lookup(i):
    """CIFAR class -> expert id for experience i, built as in the original loop from that experience's specialists
    (mappings_metadata + build_cifar_to_expert_lookup). It is the same in every run, so it is built once."""
    if i not in _expert_lookups:
        mappings = mappings_metadata(EXPERT_MODEL_NAMES[i], OUTPUT_DIR, device="cuda:0")
        _expert_lookups[i] = build_cifar_to_expert_lookup(mappings, expert_order=EXPERT_MODEL_NAMES[i])
    return _expert_lookups[i]


def apply_experience_settings(lwf_gate, config, i):
    """As the original loop did before training each experience: this experience's routing ground truth and gate
    hyperparameters (LwFGate.train creates the optimizer, the loss and the scheduler from them)."""
    lwf_gate.cifar_to_expert_lookup = expert_lookup(i).to(lwf_gate.device)
    lwf_gate.train_epochs = config[f"train_epochs_exp{i}"]
    lwf_gate.lr = config[f"lr_exp{i}"]
    lwf_gate.momentum = config[f"momentum_exp{i}"]
    lwf_gate.weight_decay = config[f"weight_decay_exp{i}"]
    lwf_gate.label_smoothing = config[f"label_smoothing_exp{i}"]
    lwf_gate.lr_schedule = config[f"lr_schedule_exp{i}"]


def state_dict_on_cpu(model):
    """CPU copy of the weights, so the saved .pt files load on any machine."""
    return {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}


# =====================================================================================================================
# ONE RUN: train experiences 0-2 with one configuration and score it on the validation stream
# =====================================================================================================================
@torch.no_grad()
def validation_accuracies(model, lookup, up_to_experience):
    """Routing accuracy (%) on each validation experience 0..up_to_experience, counted like evaluate_all_experiences:
    a sample counts as correct if the gate's highest output is the expert that owns its CIFAR class."""
    cpu_rng_state = torch.get_rng_state()  # this extra evaluation must not shift the random numbers training uses
    was_training = model.training
    model.eval()
    accuracies = []
    for j in range(up_to_experience + 1):
        loader = DataLoader(lwf_gate_val_stream_class_il[j].dataset.eval(), batch_size=EVAL_MB_SIZE, shuffle=False)
        correct = 0
        total = 0
        for batch in loader:
            images = batch[0].to(DEVICE, non_blocking=True)
            targets = lookup[batch[1].to(lookup.device)]
            if (targets < 0).any():
                raise RuntimeError(f"Validation experience {j}: CIFAR classes "
                                   f"{batch[1][(targets < 0).cpu()].unique().tolist()} are not owned by any expert.")
            predictions = model(images).argmax(1)
            correct += (predictions == targets).sum().item()
            total += targets.numel()
        accuracies.append(100.0 * correct / total)
    model.train(was_training)
    torch.set_rng_state(cpu_rng_state)
    return accuracies


def summarise_accuracies(acc_matrix):
    """acc_matrix[k] = validation routing accuracies on experiences 0..k after training experience k."""
    final_row = acc_matrix[-1]
    last = len(acc_matrix) - 1
    return {
        "final_acc": mean(final_row),
        # Stability-plasticity balance: harmonic mean of the final accuracies on all experiences (see the header)
        "balance": harmonic_mean(final_row),
        "aia": mean(mean(row) for row in acc_matrix),
        # Same definition as _compute_backward_transfer_internal (the last experience counts with BWT 0)
        "bwt": mean(final_row[j] - acc_matrix[j][j] for j in range(last + 1)),
        "acc_matrix": acc_matrix,
    }


def acc_floor(study):
    """The ACC floor of this study: ACC_FLOOR, or (ACC_FLOOR = None) run 0's final validation routing ACC, stored in the
    study when run 0 finished. None (no floor) until then."""
    return ACC_FLOOR if ACC_FLOOR is not None else study.user_attrs.get("acc_floor")


def selection_score(scores, floor):
    """What the search maximises. A run whose final validation ACC reaches the floor scores its balance (0-100).
    A run below the floor scores ACC - floor (negative), so it always ranks below every run that reaches the
    floor; among runs below the floor, the one closest to it ranks best, which steers the search towards the floor."""
    if floor is None or scores["final_acc"] >= floor:
        return scores["balance"]
    return scores["final_acc"] - floor


def result_attrs(scores, floor):
    """The results stored with every finished run (and shown in all_runs.csv)."""
    return {"selection_score": selection_score(scores, floor), "balance": scores["balance"],
            "acc_floor": floor, "acc_floor_met": floor is None or scores["final_acc"] >= floor,
            **{k: scores[k] for k in ("final_acc", "aia", "bwt", "acc_matrix")}}


def run_lwf_gate(config, trial=None):
    """Train a fresh gate with LwF on experiences 0, 1, 2 with one configuration.

    Returns (scores, checkpoints): scores from summarise_accuracies, and the gate's state_dict after each experience. If
    an Optuna trial is passed, the balance so far (harmonic mean of the validation routing accuracies) after each
    experience is reported so the pruner can stop unpromising runs.
    """
    apply_switches(config)
    for i in range(NUM_TRAINED_EXPERIENCES):
        expert_lookup(i)  # built before seeding (and only once); reading the specialist files uses no random numbers

    # Same seed for every run: same starting weights and data order, so runs differ only in their settings
    set_seed()
    RNGManager.set_random_seeds(SEED)
    model = ResNet20_DynamicModel(num_classes=NUM_EXPERTS)

    # lr, momentum, weight_decay, train_epochs, label_smoothing and lr_schedule are set for each experience below
    lwf_gate = LwFGate(model=model, device=DEVICE,
                       lr=config["lr_exp0"], momentum=config["momentum_exp0"],
                       weight_decay=config["weight_decay_exp0"], lr_decay_factor=LR_DECAY_FACTOR,
                       temperature=config["temperature"], alpha=config["alpha"],
                       train_mb_size=config["train_mb_size"], train_epochs=config["train_epochs_exp0"],
                       eval_mb_size=EVAL_MB_SIZE,
                       patience=PATIENCE, ft_shared_after=FT_SHARED_AFTER,
                       # Same evaluator as before, without the progress-bar logger (output only)
                       evaluator=EvaluationPlugin(loss_metrics(experience=True, stream=True),
                                                  loggers=[], collect_all=True),
                       eval_every=1, )

    seen_experiences = []
    seen_experiences_val = []
    acc_matrix = []
    checkpoints = []
    try:
        for experience in lwf_gate_train_stream_class_il:
            i = experience.current_experience
            if i >= NUM_TRAINED_EXPERIENCES:
                break
            apply_experience_settings(lwf_gate, config, i)
            print(f"[HPO] Experience {i}: classes {experience.classes_in_this_experience} | "
                  f"train_epochs {lwf_gate.train_epochs} | lr {lwf_gate.lr} | momentum {lwf_gate.momentum} | "
                  f"weight_decay {lwf_gate.weight_decay} | label_smoothing {lwf_gate.label_smoothing} | "
                  f"lr_schedule {lwf_gate.lr_schedule}")
            seen_experiences.append(experience)
            seen_experiences_val.append(lwf_gate_val_stream_class_il[i])
            lwf_gate.train(experience, [seen_experiences, seen_experiences_val])

            acc_matrix.append(validation_accuracies(lwf_gate.model, lwf_gate.cifar_to_expert_lookup, i))
            checkpoints.append(state_dict_on_cpu(lwf_gate.model))
            balance_so_far = harmonic_mean(acc_matrix[-1])  # stability-plasticity balance over the experiences seen
            print(f"[HPO] After experience {i}: validation routing accuracy per experience "
                  f"{[round(a, 2) for a in acc_matrix[-1]]}, average {mean(acc_matrix[-1]):.2f}%, "
                  f"balance {balance_so_far:.2f}")

            if trial is not None:
                trial.set_user_attr("acc_matrix", acc_matrix)  # kept for pruned runs too
                trial.report(balance_so_far, step=i)
                if trial.should_prune():
                    print(f"[HPO] Run {trial.number} pruned after experience {i}.")
                    raise optuna.TrialPruned()
    finally:
        del lwf_gate, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return summarise_accuracies(acc_matrix), checkpoints


# =====================================================================================================================
# OPTUNA OBJECTIVE AND KEEPING THE BEST RUN
# =====================================================================================================================
def save_best_checkpoints(checkpoints, trial_number, config, scores, floor):
    BEST_DIR.mkdir(parents=True, exist_ok=True)
    for state_dict, gate_file in zip(checkpoints, GATE_FILES):
        torch.save(state_dict, BEST_DIR / gate_file)
    info = {"trial": trial_number, "config": config, "expert_model_names": EXPERT_MODEL_NAMES,
            **result_attrs(scores, floor)}
    with open(BEST_DIR / "info.json", "w") as f:  # written last: marks the folder as complete
        json.dump(info, f, indent=2)


def objective(trial):
    config = suggest_config(trial)
    trial.set_user_attr("config", config)
    print(f"\n{'#' * 120}\n[HPO] Run {trial.number}: {config}\n{'#' * 120}")
    start = time.time()

    scores, checkpoints = run_lwf_gate(config, trial=trial)

    minutes = (time.time() - start) / 60
    if ACC_FLOOR is None and "acc_floor" not in trial.study.user_attrs and is_original_config(config):
        # Run 0 (the current settings) sets the floor for the whole study
        trial.study.set_user_attr("acc_floor", scores["final_acc"])
        print(f"[HPO] ACC floor set to run {trial.number}'s final validation routing ACC (current settings): "
              f"{scores['final_acc']:.2f}%")
    floor = acc_floor(trial.study)
    score = selection_score(scores, floor)
    trial.set_user_attr("minutes", round(minutes, 2))
    for attr, value in result_attrs(scores, floor).items():
        trial.set_user_attr(attr, value)

    # Keep the best run's gates so the winner never has to be retrained
    try:
        best_so_far = trial.study.best_value
    except ValueError:  # no finished runs yet
        best_so_far = float("-inf")
    if score > best_so_far:
        save_best_checkpoints(checkpoints, trial.number, config, scores, floor)
        print(f"[HPO] Run {trial.number} is the best so far. Gates saved to {BEST_DIR}")
    floor_note = ("no floor yet" if floor is None else
                  f"{'reaches' if scores['final_acc'] >= floor else 'is below'} the {floor:.2f}% floor")
    print(f"[HPO] Run {trial.number} finished in {minutes:.1f} min: balance {scores['balance']:.2f} | "
          f"final ACC {scores['final_acc']:.2f}% ({floor_note}) | AIA {scores['aia']:.2f}% | "
          f"BWT {scores['bwt']:+.2f}% | selection score {score:.2f}")
    return score


def mark_interrupted_runs_failed(study):
    """Runs still marked RUNNING come from an interrupted session; mark them failed so the results stay clean."""
    for trial in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
        study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
        print(f"[HPO] Run {trial.number} was interrupted last time; marked as failed.")


def export_all_runs(study):
    """Every run's settings and scores, for your write-up."""
    fields = list(ORIGINAL_CONFIG)
    with open(HPO_DIR / "all_runs.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "state", "selection_score", "balance", "final_acc", "acc_floor", "acc_floor_met",
                         "aia", "bwt", "val_acc_exp0", "val_acc_exp1", "val_acc_exp2", "experiences_run", "minutes"]
                        + fields)
        for t in study.trials:
            config = t.user_attrs.get("config") or {**t.params}
            final_row = list((t.user_attrs.get("acc_matrix") or [[]])[-1]) + [""] * 3
            writer.writerow([t.number, t.state.name,
                             "" if t.value is None else t.value, t.user_attrs.get("balance", ""),
                             t.user_attrs.get("final_acc", ""), t.user_attrs.get("acc_floor", ""),
                             t.user_attrs.get("acc_floor_met", ""),
                             t.user_attrs.get("aia", ""), t.user_attrs.get("bwt", "")] + final_row[:3] +
                            [len(t.intermediate_values), t.user_attrs.get("minutes", "")] +
                            [config.get(k, "") for k in fields])
    with open(HPO_DIR / "all_runs.json", "w") as f:
        json.dump([{"number": t.number, "state": t.state.name, "selection_score": t.value, "params": t.params,
                    "experiences_run": len(t.intermediate_values), **t.user_attrs} for t in study.trials], f, indent=2)
    print(f"✓ Saved every run's settings and scores to {HPO_DIR / 'all_runs.csv'} (and .json)")


def publish_best(study):
    """Make sure best_run holds the best run's gates, and save its settings to best_config.json.
    Nothing is copied to final_specialised_models/: the gates there are left untouched."""
    best_trial = study.best_trial
    info_path = BEST_DIR / "info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    if info.get("trial") != best_trial.number:
        # A session was interrupted right after the best run finished, before its gates were saved. Same seed and same
        # training, so retraining gives the same gates.
        print(f"[HPO] The saved gates are not from the best run (#{best_trial.number}); retraining it to recreate them.")
        scores, checkpoints = run_lwf_gate(best_trial.user_attrs["config"])
        recorded = [round(a, 4) for a in best_trial.user_attrs["acc_matrix"][-1]]
        retrained = [round(a, 4) for a in scores["acc_matrix"][-1]]
        if retrained != recorded:
            print(f"[HPO] WARNING: the retrained gate's validation routing accuracies {retrained} differ from the "
                  f"recorded {recorded}: training did not repeat exactly (e.g. a different GPU or library version than "
                  f"when the run was recorded). The gates saved in best_run are the retrained ones.")
        save_best_checkpoints(checkpoints, best_trial.number, best_trial.user_attrs["config"], scores,
                              acc_floor(study))

    shutil.copy2(info_path, HPO_DIR / "best_config.json")
    print(f"✓ The best run's gates are in {BEST_DIR} (nothing copied to {OUTPUT_DIR}/), "
          f"its settings in {HPO_DIR / 'best_config.json'}")


def same_experience_pruner(bottom_percent, n_startup_trials, n_warmup_steps, last_step):
    """Optuna pruner that stops a run whose reported value after an experience (its balance so far) is in the bottom
    `bottom_percent`% of the finished runs' values after the same experience.

    Used instead of optuna.pruners.PercentilePruner for two reasons:
      - PercentilePruner compares each run's BEST value so far. The balance over the experiences seen usually falls
        as experiences are added, so a run's best value is almost always its value after experience 0 and the pruner
        almost never fires.
      - PercentilePruner(25.0) keeps the top 25% of runs (it prunes the bottom 75%), not the other way round.
    Never prunes after the last experience: the run has finished training by then, so its result is kept."""

    class SameExperiencePercentilePruner(optuna.pruners.BasePruner):
        def prune(self, study, trial):
            step = trial.last_step
            if step is None or step < n_warmup_steps or step >= last_step:
                return False
            finished = [t.intermediate_values[step]
                        for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
                        if step in t.intermediate_values]
            if len(finished) < n_startup_trials:
                return False
            return trial.intermediate_values[step] < np.percentile(finished, bottom_percent)

    return SameExperiencePercentilePruner()


def parse_args():
    parser = argparse.ArgumentParser(description="Hyperparameter search for the LwF gating network.")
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
    # Same values as Train_Gate_LwF.py
    MATCH_AUTHOR_DISTILL = True
    MATCH_AUTHOR_LOSS = True

    # GATE: train_gating_network trains for a fixed number of epochs, so all early stopping is off
    EARLY_STOPPING_LOOP_1 = False
    EARLY_STOPPING_LOOP_2 = False
    EARLY_STOPPING_LOOP_3 = False
    EARLY_STOPPING_LOOP_4 = False
    EARLY_STOPPING_LOOP_FORMERLY_5_BUT_CHANGED_TO_CONDITIONS_THAT_RESULT_IN_WORSE_EARLY_STOPPING_LOGIC = False
    EARLY_STOPPING_LOOP_5 = False

    acc_limit = 90
    freeze_onwards = 2

    VERBOSE = False  # True prints several lines every batch, which slows the search down a lot

    DIFFERENCE_CE_DIST = False

    # GATE: all freezing is off. train_gating_network does not freeze anything, and the "old classifier rows" freezing
    # would freeze the gate's whole classifier: every one of its NUM_EXPERTS rows is "old" after experience 0.
    FREEZING_ORIGINAL = False
    FREEZING_ORIGINAL_BUT_INDEPENDENT_CONDITION_FOR_SHARED_LAYERS_AND_OLD_ROWS = False
    FREEZING_ORIGINAL_BUT_FROM_EXPERIENCE_2_ONWARDS = False
    FREEZING_ORIGINAL_BUT_FROM_EXPERIENCE_2_ONWARDS_AND_INDEPENDENT_CONDITION_FOR_SHARED_LAYERS_AND_OLD_ROWS = False
    FREEZING_SHARED_LAYERS_AFTER_EPOCH_SURPASSES_ft_shared_after_AND_INDEPENDENT_OLD_ROWS = False
    FREEZING_SHARED_LAYERS_AND_OLD_ROWS_AFTER_EPOCH_SURPASSES_ft_shared_after = False

    # ------------------------------------------------------------------ searched switches
    # Your previous value; the search overwrites it for every run (see apply_switches).
    EXPERT_WEIGHT_BETA = 0.5  # 0 = unweighted, 0.5 = softened, 1 = full inverse frequency

    print(f"MATCH_AUTHOR_DISTILL = {MATCH_AUTHOR_DISTILL}, MATCH_AUTHOR_LOSS = {MATCH_AUTHOR_LOSS}, VERBOSE = {VERBOSE}")

    args = parse_args()
    HPO_DIR.mkdir(parents=True, exist_ok=True)

    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=STUDY_STORAGE,
        load_if_exists=True,  # re-running resumes the same search
        direction="maximize",  # maximise selection_score: the balance, for runs that reach the ACC floor
        sampler=optuna.samplers.TPESampler(seed=SEED),
        # Lenient pruning: a run is stopped only if it is in the bottom 25% of finished runs' balance after the same
        # experience
        pruner=same_experience_pruner(PRUNER_BOTTOM_PERCENT, n_startup_trials=PRUNER_STARTUP_TRIALS,
                                      n_warmup_steps=PRUNER_WARMUP_STEPS, last_step=NUM_TRAINED_EXPERIENCES - 1),
    )
    mark_interrupted_runs_failed(study)
    if len(study.trials) == 0:
        if BEST_DIR.exists():
            shutil.rmtree(BEST_DIR)  # gates left from a search whose database was deleted
    else:
        # When resuming, offset the sampler seed so it does not re-propose the configurations it tried last time
        study.sampler = optuna.samplers.TPESampler(seed=SEED + len(study.trials))
        print(f"[HPO] Resuming study '{STUDY_NAME}' with {len(study.trials)} existing runs.")
    original_finished = any(is_original_config(t.user_attrs.get("config"))
                            for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,)))
    already_queued = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.WAITING,))
    if not original_finished and not already_queued:
        # The current settings always run first (again, if run 0 was interrupted: it also sets the ACC floor)
        study.enqueue_trial(ORIGINAL_CONFIG)

    study.optimize(objective, n_trials=args.trials, gc_after_trial=True)

    # ------------------------------------------------------------------ results
    completed = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
    pruned = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.PRUNED,))
    reach_floor = [t for t in completed if t.user_attrs.get("acc_floor_met")]
    floor = acc_floor(study)
    floor_text = "no" if floor is None else f"the {floor:.2f}%"
    best_trial = study.best_trial

    print(f"\n{'#' * 120}")
    print(f"Search finished: {len(completed)} completed ({len(reach_floor)} reach {floor_text} ACC floor), "
          f"{len(pruned)} pruned, {len(study.trials)} total runs.")
    print(f"Best run: #{best_trial.number}"
          + (" (your current settings)" if is_original_config(best_trial.user_attrs["config"]) else "")
          + f" | balance {best_trial.user_attrs['balance']:.2f} | final ACC {best_trial.user_attrs['final_acc']:.2f}% "
          f"| AIA {best_trial.user_attrs['aia']:.2f}% | BWT {best_trial.user_attrs['bwt']:+.2f}% "
          f"(validation routing accuracy)")
    print(f"  validation routing accuracy after each experience: {best_trial.user_attrs['acc_matrix']}")
    print("Best settings:")
    for name, value in best_trial.user_attrs["config"].items():
        print(f"    {name}: {value}")
    try:
        print("Importance of each setting (how much it moved the selection score):")
        for name, importance in optuna.importance.get_param_importances(study).items():
            print(f"    {name}: {importance:.3f}")
    except Exception as exc:  # needs enough finished runs; informational only
        print(f"    (not available: {exc})")
    print(f"{'#' * 120}\n")

    export_all_runs(study)
    publish_best(study)
    print('Training completed WITH LwFGate')
