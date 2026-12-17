import sys
from pathlib import Path
# Put the repository root on the import path so this script can import the modules at the root
# (Config_Jetson, Load_cifar100_Jetson, ...) and the scripts in the other folders, wherever it is run from.
REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import os

from Config_Jetson import set_seed

set_seed()  # supposedly ensuring seed in split_validation_class_balanced since this method does not have a seed parameter when split_validation_class_balanced is used and instead pulls from the PyTorch Global Number Generator

import torch.nn as nn
import pickle
from pathlib import Path
from ResNet20_DynamicModel_Jetson import ResNet20_DynamicModel
############ Imports for Evaluating: ##############################################################################################################################################
from avalanche.training.templates.base import TExperienceType, _experiences_parameter_as_iterable, \
    _group_experiences_by_stream

from Config_Jetson import set_seed

set_seed()  # supposedly ensuring seed in split_validation_class_balanced since this method does not have a seed parameter when split_validation_class_balanced is used and instead pulls from the PyTorch Global Number Generator
from Config_Jetson import set_device

DEVICE = set_device()
from Config_Jetson import SEED
from avalanche.training.determinism.rng_manager import RNGManager

RNGManager.set_random_seeds(SEED)
from ResNet20_DynamicModel_Jetson import ResNet20_DynamicModel
from Load_cifar100_Jetson import (nature_specialised_models_train_subset)
from Load_cifar100_Jetson import (nature_specialised_models_val_subset)
from Load_cifar100_Jetson import (nature_specialised_models_test_subset)
from Load_cifar100_Jetson import (objects_and_vehicles_specialised_models_train_subset)
from Load_cifar100_Jetson import (objects_and_vehicles_specialised_models_val_subset)
from Load_cifar100_Jetson import (objects_and_vehicles_specialised_models_test_subset)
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
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data.dataset import Dataset
from avalanche.training.templates.base_sgd import PeriodicEval
from avalanche.training.plugins.clock import Clock
from Load_cifar100_Jetson import (outdoors_specialised_models_train_subset)
from Load_cifar100_Jetson import (outdoors_specialised_models_val_subset)
from Load_cifar100_Jetson import (outdoors_specialised_models_test_subset)
from Load_cifar100_Jetson import (people_specialised_models_train_subset)
from Load_cifar100_Jetson import (people_specialised_models_val_subset)
from Load_cifar100_Jetson import (people_specialised_models_test_subset)


def map_labels_expanding_classifier_benchmark(ds, class_to_idx_new=None):
    """
    Map labels using provided mapping, or build a new one.
    Allows caller to control state management.
    """
    if class_to_idx_new is None:
        class_to_idx_new = {}

    for fine_label in sorted(ds.targets):
        fine_label_item = fine_label
        if fine_label_item not in class_to_idx_new.keys():
            class_to_idx_new[fine_label_item] = len(class_to_idx_new)

    return class_to_idx_new


class_to_idx_new = map_labels_expanding_classifier_benchmark(objects_and_vehicles_specialised_models_train_subset.dataset)
print("class_to_idx_new:", class_to_idx_new)

def new_to_original_creation(new_to_original=None):
    if new_to_original is None:
        new_to_original = {}

    for original_label, new_idx in class_to_idx_new.items():
        new_to_original[new_idx] = original_label
    return new_to_original

new_to_original = new_to_original_creation()
print("new_to_original:", new_to_original)

avl_train_objects_and_vehicles = make_avalanche_dataset(objects_and_vehicles_specialised_models_train_subset.dataset)
avl_val_objects_and_vehicles = make_avalanche_dataset(objects_and_vehicles_specialised_models_val_subset.dataset)
avl_test_objects_and_vehicles = make_avalanche_dataset(objects_and_vehicles_specialised_models_test_subset.dataset)

avl_train_objects_and_vehicles = ClassificationDataset(
    [avl_train_objects_and_vehicles],
    data_attributes=[DataAttribute(objects_and_vehicles_specialised_models_train_subset.dataset.coarse_label, "coarse_label"),
                     DataAttribute(objects_and_vehicles_specialised_models_train_subset.dataset.targets, "targets")],
)
avl_val_objects_and_vehicles = ClassificationDataset(
    [avl_val_objects_and_vehicles],
    data_attributes=[DataAttribute(objects_and_vehicles_specialised_models_val_subset.dataset.coarse_label, "coarse_label"),
                     DataAttribute(objects_and_vehicles_specialised_models_val_subset.dataset.targets, "targets")],
)
avl_test_objects_and_vehicles = ClassificationDataset(
    [avl_test_objects_and_vehicles],
    data_attributes=[DataAttribute(objects_and_vehicles_specialised_models_test_subset.dataset.coarse_label, "coarse_label"),
                     DataAttribute(objects_and_vehicles_specialised_models_test_subset.dataset.targets, "targets")],
)

objects_and_vehicles_specialised_models_benchmark = class_incremental_benchmark({"train": avl_train_objects_and_vehicles, "test": avl_test_objects_and_vehicles, "valid": avl_val_objects_and_vehicles},
                                                                  class_order=sorted(avl_train_objects_and_vehicles.targets.uniques), num_classes_per_exp=[6, 9, 10, 70])
objects_and_vehicles_specialised_models_train_stream_class_il = objects_and_vehicles_specialised_models_benchmark.streams["train"]
objects_and_vehicles_specialised_models_val_stream_class_il = objects_and_vehicles_specialised_models_benchmark.streams["valid"]
objects_and_vehicles_specialised_models_test_stream_class_il = objects_and_vehicles_specialised_models_benchmark.streams["test"]



avl_train_people = make_avalanche_dataset(people_specialised_models_train_subset.dataset)
avl_val_people = make_avalanche_dataset(people_specialised_models_val_subset.dataset)
avl_test_people = make_avalanche_dataset(people_specialised_models_test_subset.dataset)

avl_train_people = ClassificationDataset(
    [avl_train_people],
    data_attributes=[DataAttribute(people_specialised_models_train_subset.dataset.coarse_label, "coarse_label"),
                     DataAttribute(people_specialised_models_train_subset.dataset.targets, "targets")],
)
avl_val_people = ClassificationDataset(
    [avl_val_people],
    data_attributes=[DataAttribute(people_specialised_models_val_subset.dataset.coarse_label, "coarse_label"),
                     DataAttribute(people_specialised_models_val_subset.dataset.targets, "targets")],
)
avl_test_people = ClassificationDataset(
    [avl_test_people],
    data_attributes=[DataAttribute(people_specialised_models_test_subset.dataset.coarse_label, "coarse_label"),
                     DataAttribute(people_specialised_models_test_subset.dataset.targets, "targets")],
)

people_specialised_models_benchmark = class_incremental_benchmark({"train": avl_train_people, "test": avl_test_people, "valid": avl_val_people},
                                                                  class_order=sorted(avl_train_people.targets.uniques), num_classes_per_exp=[2, 2, 1, 94])

# IMPORTANT!!!!! This time, we do want to keep these as streams and NOT to further divide each stream into its composing experiences. This time,
# since class_incremental_benchmark is actually being used to create a CLScenario for use in training in a class-IL manner, and NOT as functionality
# for splitting the dataset into specialised model subsets (as we did previously in Load_Cifar100_v7.py, when class_incremental_benchmark was used
# last), we want to keep the stream objects intact without breaking them apart into its composing experience objects, as the experience objects are
# to be managed by the Avalanche training functionality/training loop to ensure the specialised model is trained in a class_IL manner with each
# experience being used for a subsequent incremental training round.
people_specialised_models_train_stream_class_il = people_specialised_models_benchmark.streams["train"]
people_specialised_models_val_stream_class_il = people_specialised_models_benchmark.streams["valid"]
people_specialised_models_test_stream_class_il = people_specialised_models_benchmark.streams["test"]


avl_train_outdoors = make_avalanche_dataset(outdoors_specialised_models_train_subset.dataset)
avl_val_outdoors = make_avalanche_dataset(outdoors_specialised_models_val_subset.dataset)
avl_test_outdoors = make_avalanche_dataset(outdoors_specialised_models_test_subset.dataset)


avl_train_outdoors = ClassificationDataset(
    [avl_train_outdoors],
    data_attributes=[DataAttribute(outdoors_specialised_models_train_subset.dataset.coarse_label, "coarse_label"),
                     DataAttribute(outdoors_specialised_models_train_subset.dataset.targets,"targets")],
)
avl_val_outdoors = ClassificationDataset(
    [avl_val_outdoors],
    data_attributes=[DataAttribute(outdoors_specialised_models_val_subset.dataset.coarse_label, "coarse_label"),
                     DataAttribute(outdoors_specialised_models_val_subset.dataset.targets, "targets")],
)
avl_test_outdoors = ClassificationDataset(
    [avl_test_outdoors],
    data_attributes=[DataAttribute(outdoors_specialised_models_test_subset.dataset.coarse_label, "coarse_label"),
                     DataAttribute(outdoors_specialised_models_test_subset.dataset.targets, "targets")],
)

outdoors_specialised_models_benchmark = class_incremental_benchmark({"train": avl_train_outdoors, "test": avl_test_outdoors, "valid": avl_val_outdoors},
                                                                    class_order=sorted(avl_train_outdoors.targets.uniques), num_classes_per_exp=[2, 2, 2, 2, 69]) # which is equivalent to num_experiences=5 due to the reasons explained in previous version)

# IMPORTANT!!!!! This time, we do want to keep these as streams and NOT to further divide each stream into its composing experiences. This time,
# since class_incremental_benchmark is actually being used to create a CLScenario for use in training in a class-IL manner, and NOT as functionality
# for splitting the dataset into specialised model subsets (as we did previously in Load_Cifar100_v7.py, when class_incremental_benchmark was used
# last), we want to keep the stream objects intact without breaking them apart into its composing experience objects, as the experience objects are
# to be managed by the Avalanche training functionality/training loop to ensure the specialised model is trained in a class_IL manner with each
# experience being used for a subsequent incremental training round.
outdoors_specialised_models_train_stream_class_il = outdoors_specialised_models_benchmark.streams["train"]
outdoors_specialised_models_val_stream_class_il = outdoors_specialised_models_benchmark.streams["valid"]
outdoors_specialised_models_test_stream_class_il = outdoors_specialised_models_benchmark.streams["test"]





avl_train_nature = make_avalanche_dataset(nature_specialised_models_train_subset.dataset)
avl_val_nature = make_avalanche_dataset(nature_specialised_models_val_subset.dataset)
avl_test_nature = make_avalanche_dataset(nature_specialised_models_test_subset.dataset)


avl_train_nature = ClassificationDataset(
    [avl_train_nature],
    data_attributes=[DataAttribute(nature_specialised_models_train_subset.dataset.coarse_label, "coarse_label"),
                     DataAttribute(nature_specialised_models_train_subset.dataset.targets, "targets")],
)
avl_val_nature = ClassificationDataset(
    [avl_val_nature],
    data_attributes=[DataAttribute(nature_specialised_models_val_subset.dataset.coarse_label, "coarse_label"),
                     DataAttribute(nature_specialised_models_val_subset.dataset.targets, "targets")],
)
avl_test_nature = ClassificationDataset(
    [avl_test_nature],
    data_attributes=[DataAttribute(nature_specialised_models_test_subset.dataset.coarse_label, "coarse_label"),
                     DataAttribute(nature_specialised_models_test_subset.dataset.targets, "targets")],
)

# Same as original above, but nature_specialised_models_val_stream_class_il[4] now contains the 3 last classes of the specialised model, in case I even wanna use
# nature_specialised_models_val_stream_class_il[4] for the global model
nature_specialised_models_benchmark = class_incremental_benchmark(
    {"train": avl_train_nature, "test": avl_test_nature, "valid": avl_val_nature},
    class_order=sorted(avl_train_nature.targets.uniques), num_classes_per_exp=[3, 3, 3, 3, 3, 82])


# IMPORTANT!!!!! This time, we do want to keep these as streams and NOT to further divide each stream into its composing experiences. This time,
# since class_incremental_benchmark is actually being used to create a CLScenario for use in training in a class-IL manner, and NOT as functionality
# for splitting the dataset into specialised model subsets (as we did previously in Load_Cifar100_v7.py, when class_incremental_benchmark was used
# last), we want to keep the stream objects intact without breaking them apart into its composing experience objects, as the experience objects are
# to be managed by the Avalanche training functionality/training loop to ensure the specialised model is trained in a class_IL manner with each
# experience being used for a subsequent incremental training round.
nature_specialised_models_train_stream_class_il = nature_specialised_models_benchmark.streams["train"]
nature_specialised_models_val_stream_class_il = nature_specialised_models_benchmark.streams["valid"]
nature_specialised_models_test_stream_class_il = nature_specialised_models_benchmark.streams["test"]


from Load_cifar100_Jetson import avl_test
from torch.utils.data import ConcatDataset, DataLoader
import torch.nn.functional as F
import torch

VERBOSE = False

# EVALUATION
test_stream_dict = {}
test_stream_dict[
    "outdoors_specialised_models_test_stream_class_il_variable"] = outdoors_specialised_models_test_stream_class_il
test_stream_dict[
    "nature_specialised_models_test_stream_class_il_variable"] = nature_specialised_models_test_stream_class_il
test_stream_dict[
    "people_specialised_models_test_stream_class_il_variable"] = people_specialised_models_test_stream_class_il
test_stream_dict[
    "objects_and_vehicles_specialised_models_test_stream_class_il_variable"] = objects_and_vehicles_specialised_models_test_stream_class_il

for test_stream_name, test_stream in test_stream_dict.items():
    for test_exp in test_stream:
        if len(test_exp.dataset) != 0:
            print(
                f"{test_stream_name}.Exp{test_exp.current_experience}.dataset.coarse_label.uniques (coarse_labels of TEST)",
                test_exp.dataset.coarse_label.uniques
            )

            print(
                f"{test_stream_name}.Exp{test_exp.current_experience}.dataset.targets.uniques (targets of TEST)",
                test_exp.dataset.targets.uniques
            )

print("type", type(outdoors_specialised_models_test_stream_class_il[0].dataset))

combined_dataset_outdoors = ConcatDataset([
    outdoors_specialised_models_test_stream_class_il[0].dataset,
    outdoors_specialised_models_test_stream_class_il[1].dataset,
    outdoors_specialised_models_test_stream_class_il[2].dataset,
])

combined_dataset_nature = ConcatDataset([
    nature_specialised_models_test_stream_class_il[0].dataset,
    nature_specialised_models_test_stream_class_il[1].dataset,
    nature_specialised_models_test_stream_class_il[2].dataset,
])

combined_dataset_people = ConcatDataset([
    people_specialised_models_test_stream_class_il[0].dataset,
    people_specialised_models_test_stream_class_il[1].dataset,
    people_specialised_models_test_stream_class_il[2].dataset,
])

combined_dataset_objects_and_vehicles = ConcatDataset([
    objects_and_vehicles_specialised_models_test_stream_class_il[0].dataset,
    objects_and_vehicles_specialised_models_test_stream_class_il[1].dataset,
    objects_and_vehicles_specialised_models_test_stream_class_il[2].dataset,
])

combined_dataset = ConcatDataset([
    combined_dataset_outdoors,
    combined_dataset_nature,
    combined_dataset_people,
    combined_dataset_objects_and_vehicles
])

test_loader = DataLoader(
    combined_dataset,
    batch_size=32,
    shuffle=False
)
print("print test_loader", test_loader)
print("print test_loader.dataset", test_loader.dataset)

nature_loader = DataLoader(
    combined_dataset_nature,
    batch_size=32,
    shuffle=False
)

outdoors_loader = DataLoader(
    combined_dataset_outdoors,
    batch_size=32,
    shuffle=False
)
people_loader = DataLoader(
    combined_dataset_people,
    batch_size=32,
    shuffle=False
)
objects_and_vehicles_loader = DataLoader(
    combined_dataset_objects_and_vehicles,
    batch_size=32,
    shuffle=False
)
combined_dataset_objects_and_vehicles_TRAIN = ConcatDataset([
    objects_and_vehicles_specialised_models_train_stream_class_il[0].dataset,
    objects_and_vehicles_specialised_models_train_stream_class_il[1].dataset,
    objects_and_vehicles_specialised_models_train_stream_class_il[2].dataset,
])
objects_and_vehicles_TRAIN_loader = DataLoader(
    combined_dataset_objects_and_vehicles_TRAIN,
    batch_size=32,
    shuffle=False
)

combined_dataset_without_objects_and_vehicles = ConcatDataset([
    combined_dataset_outdoors,
    combined_dataset_nature,
    combined_dataset_people
])

test_loader_without_objects_and_vehicles = DataLoader(
    combined_dataset_without_objects_and_vehicles,
    batch_size=32,
    shuffle=False
)

# TRAIN DATASET all specialised train subsets together
combined_dataset_outdoors_train = ConcatDataset([
    outdoors_specialised_models_train_stream_class_il[0].dataset,
    outdoors_specialised_models_train_stream_class_il[1].dataset,
    outdoors_specialised_models_train_stream_class_il[2].dataset,
])

combined_dataset_nature_train = ConcatDataset([
    nature_specialised_models_train_stream_class_il[0].dataset,
    nature_specialised_models_train_stream_class_il[1].dataset,
    nature_specialised_models_train_stream_class_il[2].dataset,
])

combined_dataset_people_train = ConcatDataset([
    people_specialised_models_train_stream_class_il[0].dataset,
    people_specialised_models_train_stream_class_il[1].dataset,
    people_specialised_models_train_stream_class_il[2].dataset,
])

combined_dataset_objects_and_vehicles_train = ConcatDataset([
    objects_and_vehicles_specialised_models_train_stream_class_il[0].dataset,
    objects_and_vehicles_specialised_models_train_stream_class_il[1].dataset,
    objects_and_vehicles_specialised_models_train_stream_class_il[2].dataset,
])

combined_dataset_train = ConcatDataset([
    combined_dataset_outdoors_train,
    combined_dataset_nature_train,
    combined_dataset_people_train,
    combined_dataset_objects_and_vehicles_train
])

train_loader = DataLoader(
    combined_dataset_train,
    batch_size=32,
    shuffle=True
)
print("print train_loader", train_loader)
print("print train_loader.dataset", train_loader.dataset)

combined_dataset_outdoors_first_experience_test = ConcatDataset([
    outdoors_specialised_models_test_stream_class_il[0].dataset,
])

combined_dataset_nature_first_experience_test = ConcatDataset([
    nature_specialised_models_test_stream_class_il[0].dataset,
])

combined_dataset_people_first_experience_test = ConcatDataset([
    people_specialised_models_test_stream_class_il[0].dataset,
])

combined_dataset_objects_and_vehicles_first_experience_test = ConcatDataset([
    objects_and_vehicles_specialised_models_test_stream_class_il[0].dataset,
])

combined_dataset_first_experience_test = ConcatDataset([
    combined_dataset_outdoors_first_experience_test,
    combined_dataset_nature_first_experience_test,
    combined_dataset_people_first_experience_test,
    combined_dataset_objects_and_vehicles_first_experience_test
])

first_experience_test_loader = DataLoader(
    combined_dataset_first_experience_test,
    batch_size=32,
    shuffle=False
)
print("print first_experience_test_loader", first_experience_test_loader)
print("print first_experience_test_loader.dataset", first_experience_test_loader.dataset)

combined_dataset_outdoors_middle_experience_test = ConcatDataset([
    outdoors_specialised_models_test_stream_class_il[1].dataset,
])

combined_dataset_nature_middle_experience_test = ConcatDataset([
    nature_specialised_models_test_stream_class_il[1].dataset,
])

combined_dataset_people_middle_experience_test = ConcatDataset([
    people_specialised_models_test_stream_class_il[1].dataset,
])

combined_dataset_objects_and_vehicles_middle_experience_test = ConcatDataset([
    objects_and_vehicles_specialised_models_test_stream_class_il[1].dataset,
])

combined_dataset_middle_experience_test = ConcatDataset([
    combined_dataset_outdoors_middle_experience_test,
    combined_dataset_nature_middle_experience_test,
    combined_dataset_people_middle_experience_test,
    combined_dataset_objects_and_vehicles_middle_experience_test
])

middle_experience_test_loader = DataLoader(
    combined_dataset_middle_experience_test,
    batch_size=32,
    shuffle=False
)
print("print middle_experience_test_loader", middle_experience_test_loader)
print("print middle_experience_test_loader.dataset", middle_experience_test_loader.dataset)

combined_dataset_outdoors_last_experience_test = ConcatDataset([
    outdoors_specialised_models_test_stream_class_il[2].dataset,
])

combined_dataset_nature_last_experience_test = ConcatDataset([
    nature_specialised_models_test_stream_class_il[2].dataset,
])

combined_dataset_people_last_experience_test = ConcatDataset([
    people_specialised_models_test_stream_class_il[2].dataset,
])

combined_dataset_objects_and_vehicles_last_experience_test = ConcatDataset([
    objects_and_vehicles_specialised_models_test_stream_class_il[2].dataset,
])

combined_dataset_last_experience_test = ConcatDataset([
    combined_dataset_outdoors_last_experience_test,
    combined_dataset_nature_last_experience_test,
    combined_dataset_people_last_experience_test,
    combined_dataset_objects_and_vehicles_last_experience_test
])

last_experience_test_loader = DataLoader(
    combined_dataset_last_experience_test,
    batch_size=32,
    shuffle=False
)
print("print last_experience_test_loader", last_experience_test_loader)
print("print last_experience_test_loader.dataset", last_experience_test_loader.dataset)

combined_dataset_outdoors_last_experience_train = ConcatDataset([
    outdoors_specialised_models_train_stream_class_il[2].dataset,
])

combined_dataset_nature_last_experience_train = ConcatDataset([
    nature_specialised_models_train_stream_class_il[2].dataset,
])

combined_dataset_people_last_experience_train = ConcatDataset([
    people_specialised_models_train_stream_class_il[2].dataset,
])

combined_dataset_objects_and_vehicles_last_experience_train = ConcatDataset([
    objects_and_vehicles_specialised_models_train_stream_class_il[2].dataset,
])

combined_dataset_last_experience_train = ConcatDataset([
    combined_dataset_outdoors_last_experience_train,
    combined_dataset_nature_last_experience_train,
    combined_dataset_people_last_experience_train,
    combined_dataset_objects_and_vehicles_last_experience_train
])

last_experience_train_loader = DataLoader(
    combined_dataset_last_experience_train,
    batch_size=32,
    shuffle=True
)
print("print last_experience_train_loader", last_experience_train_loader)
print("print last_experience_train_loader.dataset", last_experience_train_loader.dataset)

# VAL DATASET all specialised val subsets together
combined_dataset_outdoors_val = ConcatDataset([
    outdoors_specialised_models_val_stream_class_il[0].dataset,
    outdoors_specialised_models_val_stream_class_il[1].dataset,
    outdoors_specialised_models_val_stream_class_il[2].dataset,
])

combined_dataset_nature_val = ConcatDataset([
    nature_specialised_models_val_stream_class_il[0].dataset,
    nature_specialised_models_val_stream_class_il[1].dataset,
    nature_specialised_models_val_stream_class_il[2].dataset,
])

combined_dataset_people_val = ConcatDataset([
    people_specialised_models_val_stream_class_il[0].dataset,
    people_specialised_models_val_stream_class_il[1].dataset,
    people_specialised_models_val_stream_class_il[2].dataset,
])

combined_dataset_objects_and_vehicles_val = ConcatDataset([
    objects_and_vehicles_specialised_models_val_stream_class_il[0].dataset,
    objects_and_vehicles_specialised_models_val_stream_class_il[1].dataset,
    objects_and_vehicles_specialised_models_val_stream_class_il[2].dataset,
])

combined_dataset_val = ConcatDataset([
    combined_dataset_outdoors_val,
    combined_dataset_nature_val,
    combined_dataset_people_val,
    combined_dataset_objects_and_vehicles_val
])

val_loader = DataLoader(
    combined_dataset_val,
    batch_size=32,
    shuffle=True
)
print("print val_loader", val_loader)
print("print val_loader.dataset", val_loader.dataset)

from collections import Counter

all_labels = []

for i in range(len(combined_dataset)):
    sample = combined_dataset[i]

    label = sample[1]

    all_labels.append(int(label))

print(Counter(all_labels))
print("Unique labels:", sorted(set(all_labels)))
print("Number of unique labels:", len(set(all_labels)))

for batch in test_loader:
    print(type(batch))
    print(len(batch))
    for i, item in enumerate(batch):
        print(i, type(item), getattr(item, "shape", None))
        print(type(batch))
    break

avl_test_loader = DataLoader(
    avl_test,
    batch_size=128,
    shuffle=False
)


def unpack_minibatch(mbatch):
    """Check if the current mini-batch has 3 components."""
    mbatch = mbatch
    assert mbatch is not None

    if isinstance(mbatch, tuple):
        mbatch = list(mbatch)
        mbatch = mbatch

    for i in range(len(mbatch)):
        if isinstance(mbatch[i], dict):
            # Move all tensor values in the dictionary to the specified device
            mbatch[i] = {
                key: value.to(non_blocking=True)
                for key, value in mbatch[i].items()
            }
        elif isinstance(mbatch[i], torch.Tensor):
            # Directly move the tensor to the specified device
            mbatch[i] = mbatch[i].to(non_blocking=True)
        else:
            # Optionally handle other cases (e.g., raise an error if unsupported types are encountered)
            raise TypeError(f"Unsupported type in batch: {type(mbatch[i])}")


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


class GlobalSpecialistModel(nn.Module):

    def __init__(
            self,
            outdoors_model,
            nature_model,
            people_model,
            objects_and_vehicles_model,
            outdoors_indices,
            nature_indices,
            people_indices,
            objects_and_vehicles_indices,
            outdoors_num_classes,
            nature_num_classes,
            people_num_classes,
            objects_num_classes,
            num_classes=45,
    ):
        super().__init__()

        self.outdoors = outdoors_model
        self.nature = nature_model
        self.people = people_model
        self.objects_and_vehicles = (
            objects_and_vehicles_model
        )

        self.outdoors_num_classes = (
            outdoors_num_classes
        )

        self.nature_num_classes = (
            nature_num_classes
        )

        self.people_num_classes = (
            people_num_classes
        )

        self.objects_num_classes = (
            objects_num_classes
        )

        self.num_classes = num_classes

        self.register_buffer(
            "outdoors_indices",
            outdoors_indices.long()
        )

        self.register_buffer(
            "nature_indices",
            nature_indices.long()
        )

        self.register_buffer(
            "people_indices",
            people_indices.long()
        )

        self.register_buffer(
            "objects_and_vehicles_indices",
            objects_and_vehicles_indices.long()
        )

        self.outdoors_task_id = [9, 10]
        self.nature_task_id = [2, 4, 17]
        self.people_task_id = [14]
        self.objects_and_vehicles_task_id = [3, 5, 6, 18, 19]

    def get_batch_task_ids(self, batch_task_ids_get: torch.Tensor):
        batch_task_ids_get = batch_task_ids_get.unique()
        batch_task_ids_list = batch_task_ids_get.tolist()
        self.batch_task_ids_get = batch_task_ids_list

    def set_batch_task_ids(self):
        return self.batch_task_ids_get

    def forward(self, x):

        task_id = self.batch_task_ids_get

        outdoors_logits = self.outdoors(x)[
            :, :self.outdoors_num_classes
        ]

        prediction_outdoors_logits1 = torch.argmax(outdoors_logits, dim=0)
        prediction_outdoors_logits2 = torch.argmax(outdoors_logits, dim=1)
        prediction_outdoors_logits3 = torch.argmax(outdoors_logits, dim=-1)

        nature_logits = self.nature(x)[
            :, :self.nature_num_classes
        ]

        prediction_nature_logits1 = torch.argmax(nature_logits, dim=-0)
        prediction_nature_logits2 = torch.argmax(nature_logits, dim=1)
        prediction_nature_logits3 = torch.argmax(nature_logits, dim=-1)

        people_logits = self.people(x)[
            :, :self.people_num_classes
        ]

        prediction_people_logits1 = torch.argmax(people_logits, dim=0)
        prediction_people_logits2 = torch.argmax(people_logits, dim=1)
        prediction_people_logits3 = torch.argmax(people_logits, dim=-1)

        objects_logits = self.objects_and_vehicles(x)[
            :, :self.objects_num_classes
        ]

        prediction_objects_logits1 = torch.argmax(objects_logits, dim=0)
        prediction_objects_logits2 = torch.argmax(objects_logits, dim=1)
        prediction_objects_logits3 = torch.argmax(objects_logits, dim=-1)

        global_logits = outdoors_logits.new_full(
            (x.size(0), self.num_classes),
            -1e9,
        )
        for task_id_el in task_id:
            if task_id_el in self.outdoors_task_id:
                global_logits[
                    :, self.outdoors_indices
                ] = outdoors_logits

            if task_id_el in self.nature_task_id:
                global_logits[
                    :, self.nature_indices
                ] = nature_logits

            if task_id_el in self.people_task_id:
                global_logits[
                    :, self.people_indices
                ] = people_logits

            if task_id_el in self.objects_and_vehicles_task_id:
                global_logits[
                    :, self.objects_and_vehicles_indices
                ] = objects_logits

        return global_logits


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


def map_original_to_aggregated(targets_tensor, original_to_aggregated=original_to_aggregated_dict):
    aggregated_targets_tensor = torch.tensor(
        [
            original_to_aggregated[int(element.item())] for element in targets_tensor
        ],
        device=targets_tensor.device,
        dtype=torch.long
    )

    return aggregated_targets_tensor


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
        num_global_classes=45,
):
    all_indices = torch.cat(
        list(local_to_global_indices.values())
    )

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

    expected = torch.arange(num_global_classes)

    if not torch.equal(
            torch.sort(unique_indices).values,
            expected,
    ):
        raise RuntimeError(
            "The specialist mappings do not cover "
            "every global class index from 0 to 44."
        )

    print(
        "✓ All 45 global class positions are "
        "covered exactly once."
    )


def resolve_model_path(model_dir, model_name):
    candidates = [f"{model_dir}{model_name}_model.pt",
                  f"{model_dir}final_{model_name}_model.pt"]
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"None of these exist: {candidates}")

def FORMERLY_aggregate_models_all_layers_with_feature_averaging(
        model_names: list,
        #model_dir: Path,
        device: str = 'cpu'
) -> nn.Module:
    print("\n" + "=" * 80)
    print("COMPLETE MODEL AGGREGATION - ALL LAYERS WITH FEATURE AVERAGING")
    print("=" * 80 + "\n")

    model_dir = f"../training_scripts/re-running_experiments_specialised_models/"#model_dir = f"../training_scripts/re-running_experiments_specialised_models/"
    models = {}
    mappings = {}
    num_subset_classes = {}

    # Load all models and their mappings
    print("Step 1: Loading specialized models...")
    local_to_global_indices = {}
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
            model = ResNet20_DynamicModel(num_classes=classifier_size)
            model.load_state_dict(state_dict)
            models[model_name] = model
            # classifier_size_experience += classifier_size
            # print("classifier_size_experience", classifier_size_experience)

            # Load mapping
            with open(f"{model_dir}{model_name}_metadata.pkl", 'rb') as f:
                metadata = pickle.load(f)
            mappings[model_name] = metadata['new_to_original']
            num_subset_classes[model_name] = metadata['num_subset_classes']

            num_subset_classes[model_name] = metadata['num_subset_classes']

            if num_subset_classes[model_name] != classifier_size:
                raise RuntimeError(
                    f"{model_name}: metadata says {num_subset_classes[model_name]} "
                    f"classes but classifier has {classifier_size} rows"
                )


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
        num_global_classes=45,
    )

    global_model = GlobalSpecialistModel(
        outdoors_model=models["final_outdoors"],

        nature_model=models["final_nature"],

        people_model=models["final_people"],

        objects_and_vehicles_model=(
            models["final_objects_and_vehicles"]
        ),

        outdoors_indices=(
            local_to_global_indices["final_outdoors"]
        ),

        nature_indices=(
            local_to_global_indices["final_nature"]
        ),

        people_indices=(
            local_to_global_indices["final_people"]
        ),

        objects_and_vehicles_indices=(
            local_to_global_indices[
                "final_objects_and_vehicles"
            ]
        ),

        outdoors_num_classes=(
            num_subset_classes["final_outdoors"]
        ),

        nature_num_classes=(
            num_subset_classes["final_nature"]
        ),

        people_num_classes=(
            num_subset_classes["final_people"]
        ),

        objects_num_classes=(
            num_subset_classes[
                "final_objects_and_vehicles"
            ]
        ),

        num_classes=45,
    )

    return global_model


# Save and Test
def save_global_model(global_model: nn.Module,
                      output_path: Path):
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    # Save model weights
    model_path = output_path / 'MoE_TASK-IL_BASELINE_model.pt'
    torch.save(global_model.state_dict(), model_path)
    print(f"✓ Saved global model to {model_path}")


def fine_tune_aggregated_model(
        model: nn.Module,
        loader: torch.utils.data.DataLoader,
        fine_tune_epochs: int = 10,
        lr: float = 1e-4,
        momentum: float = 0.9,
        weight_decay: float = 5e-4,
):
    """
    Fine-tune an aggregated/global model.

    Args:
        model:
            Aggregated model to fine-tune.

        loader:
            DataLoader containing:
                batch_data, batch_labels, batch_task_ids

        fine_tune_epochs:
            Number of fine-tuning epochs.

        lr:
            Learning rate used for fine-tuning.

    Returns:
        Fine-tuned model.
    """

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
    )

    model.train()

    cifar_to_global = (
        build_cifar_to_global_lookup(
            original_to_aggregated_dict
        )
    )

    for epoch in range(fine_tune_epochs):

        # Reset statistics at the beginning of EACH epoch
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for batch_data, batch_labels, batch_task_ids in loader:
            # Move minibatch to the same device as the model

            # Clear gradients from previous minibatch
            optimizer.zero_grad()

            # Forward pass
            logits = model(batch_data)

            batch_labels = cifar_to_global[
                batch_labels
            ]

            # Calculate loss
            loss = F.cross_entropy(
                logits,
                batch_labels,
                reduction="mean"
            )

            # Calculate gradients
            loss.backward()

            # Update model parameters
            optimizer.step()

            # ---------------------------------
            # Statistics
            # ---------------------------------

            batch_size = batch_labels.size(0)

            total_loss += loss.item() * batch_size

            predictions = torch.argmax(
                logits,
                dim=1
            )

            total_correct += (
                    predictions == batch_labels
            ).sum().item()

            total_samples += batch_size

        # ---------------------------------
        # Epoch statistics
        # ---------------------------------

        avg_loss = (
            total_loss / total_samples
            if total_samples > 0
            else 0.0
        )

        accuracy = (
            100.0 * total_correct / total_samples
            if total_samples > 0
            else 0.0
        )

        print(
            f"Epoch {epoch + 1}/{fine_tune_epochs} | "
            f"Loss: {avg_loss:.6f} | "
            f"Accuracy: {accuracy:.2f}%"
        )

    return model


def evaluate_global_specialist_model(
        global_model,
        loader,
        original_to_aggregated_dict: dict,
        output_message: str,
        device="cpu",
):
    global_model.eval()

    cifar_to_global = (
        build_cifar_to_global_lookup(
            original_to_aggregated_dict
        ).to(device)
    )

    total = 0
    correct = 0
    total_loss = 0.0

    with torch.no_grad():

        for (
                batch_data,
                batch_labels,
                batch_task_ids,
        ) in loader:

            batch_data = batch_data.to(device)

            batch_labels = batch_labels.to(device)

            # -----------------------------------------
            # Original CIFAR label -> global 0..44
            # -----------------------------------------

            global_targets = cifar_to_global[
                batch_labels
            ]

            if torch.any(global_targets < 0):
                invalid_labels = torch.unique(
                    batch_labels[
                        global_targets < 0
                        ]
                )

                raise RuntimeError(
                    "Found classes outside the "
                    "45-class global model: "
                    f"{invalid_labels.tolist()}"
                )

            # -----------------------------------------
            # One task-agnostic global forward pass
            # -----------------------------------------

            global_model.get_batch_task_ids(batch_task_ids)

            global_logits = global_model(batch_data)

            assert global_logits.shape[1] == 45

            # -----------------------------------------
            # Loss
            # -----------------------------------------

            loss = F.cross_entropy(
                global_logits,
                global_targets,
            )

            # -----------------------------------------
            # Prediction
            # -----------------------------------------

            predictions = global_logits.argmax(
                dim=1
            )

            batch_size = batch_labels.size(0)

            total_loss += (
                    loss.item() * batch_size
            )

            correct += (
                    predictions == global_targets
            ).sum().item()

            total += batch_size

    accuracy = correct / total

    avg_loss = total_loss / total

    print(
        f"{output_message} --> Loss = {avg_loss:.6f} | Accuracy = {accuracy * 100:.2f}%"
    )


# MAIN EXECUTION
def main():
    #ALWAYS COMMENTED-OUT, not commented-out due to re-running_experiments_specialised_models #MODEL_DIR = Path("re-running_experiments_specialised_models_BASELINE")
    #ALWAYS COMMENTED-OUT, not commented-out due to re-running_experiments_specialised_models #MODEL_DIR.mkdir(parents=True, exist_ok=True)
    #ALWAYS COMMENTED-OUT, not commented-out due to re-running_experiments_specialised_models #OUTPUT_DIR = Path('re-running_experiments_specialised_models_BASELINE')
    #ALWAYS COMMENTED-OUT, not commented-out due to re-running_experiments_specialised_models #OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DEVICE = 'cpu'

    model_names = ['final_outdoors', 'final_nature', 'final_people', 'final_objects_and_vehicles']

    try:

        global_model = FORMERLY_aggregate_models_all_layers_with_feature_averaging(
            model_names=model_names,
            #ALWAYS COMMENTED-OUT, not commented-out due to re-running_experiments_specialised_models  #model_dir=Path("C:\Users\lamus\PycharmProjects\FurtherExperiments_ExemplarFreeClass-IL_EdgeAI\final_specialised_models"),
            device=DEVICE
        )

        # Save
        #save_global_model(global_model, OUTPUT_DIR)

        #print("=" * 80)
        #print(f"\nGlobal model ready for inference:")
        #print(f"\nModel saved to: {OUTPUT_DIR / 'MoE_TASK-IL_BASELINE_model.pt'}")
        #print("=" * 80 + "\n")

        return global_model

    except Exception as e:
        print(f"\n✗ MoE TASK-IL baseline pipeline failed: {e}")
        raise


FINE_TUNE = False
if __name__ == '__main__':
    global_model = main()

    # evaluate_global_specialist_model(global_model, test_loader_without_objects_and_vehicles, "Evaluating global model on test_loader_without_objects_and_vehicles")
    evaluate_global_specialist_model(global_model, test_loader, original_to_aggregated_dict,
                                     "Evaluating global model on test_loader (i.e. on the ENTIRE TEST SET)")
    evaluate_global_specialist_model(global_model, outdoors_loader, original_to_aggregated_dict,
                                     "Evaluating global model on outdoors_loader")
    evaluate_global_specialist_model(global_model, nature_loader, original_to_aggregated_dict,
                                     "Evaluating global model on nature_loader")
    evaluate_global_specialist_model(global_model, people_loader, original_to_aggregated_dict,
                                     "Evaluating global model on people_loader")
    evaluate_global_specialist_model(global_model, objects_and_vehicles_loader, original_to_aggregated_dict,
                                     "Evaluating global model on objects_and_vehicles_loader")

    print("\n\n")
    evaluate_global_specialist_model(global_model, first_experience_test_loader, original_to_aggregated_dict,
                                     "Evaluating global model on first_experience_test_loader")
    evaluate_global_specialist_model(global_model, middle_experience_test_loader, original_to_aggregated_dict,
                                     "Evaluating global model on middle_experience_test_loader")
    evaluate_global_specialist_model(global_model, last_experience_test_loader, original_to_aggregated_dict,
                                     "Evaluating global model on last_experience_test_loader")

    if FINE_TUNE:
        print("\n\n############# FINE-TUNED GLOBAL MODEL EVALUATION BEGINS NOW!!!! #############")
        fine_tuned_global_model = fine_tune_aggregated_model(global_model, train_loader, lr=0.001, momentum=0.9,
                                                             weight_decay=5e-4)  # device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        # evaluate_global_specialist_model(fine_tuned_global_model, test_loader_without_objects_and_vehicles, "Evaluating FINE-TUNED global model on test_loader_without_objects_and_vehicles")
        evaluate_global_specialist_model(fine_tuned_global_model, test_loader, original_to_aggregated_dict,
                                         "Evaluating FINE-TUNED global model on test_loader (i.e. on the ENTIRE TEST SET)")
        evaluate_global_specialist_model(fine_tuned_global_model, outdoors_loader, original_to_aggregated_dict,
                                         "Evaluating FINE-TUNED global model on outdoors_loader")
        evaluate_global_specialist_model(fine_tuned_global_model, nature_loader, original_to_aggregated_dict,
                                         "Evaluating FINE-TUNED global model on nature_loader")
        evaluate_global_specialist_model(fine_tuned_global_model, people_loader, original_to_aggregated_dict,
                                         "Evaluating FINE-TUNED global model on people_loader")
        evaluate_global_specialist_model(fine_tuned_global_model, objects_and_vehicles_loader,
                                         original_to_aggregated_dict,
                                         "Evaluating FINE-TUNED global model on objects_and_vehicles_loader")

        # In Alternatives_to_Aggregation_TASK-IL_BASELINE.py, function fine_tuned_global_model() has
        # been modified to work with GlobalSpecialistModel, and for task-id baseline, FINE-TUNING leads to WORSE RESULTS!!!! I have double-checked this!!!
        global_model = main()

        # evaluate_global_specialist_model(global_model, test_loader_without_objects_and_vehicles, "Evaluating global model on test_loader_without_objects_and_vehicles")
        evaluate_global_specialist_model(global_model, test_loader, original_to_aggregated_dict,
                                         "Evaluating global model on test_loader (i.e. on the ENTIRE TEST SET)")
        evaluate_global_specialist_model(global_model, outdoors_loader, original_to_aggregated_dict,
                                         "Evaluating global model on outdoors_loader")
        evaluate_global_specialist_model(global_model, nature_loader, original_to_aggregated_dict,
                                         "Evaluating global model on nature_loader")
        evaluate_global_specialist_model(global_model, people_loader, original_to_aggregated_dict,
                                         "Evaluating global model on people_loader")
        evaluate_global_specialist_model(global_model, objects_and_vehicles_loader, original_to_aggregated_dict,
                                         "Evaluating global model on objects_and_vehicles_loader")
        print(
            "\n\n############# FINE-TUNED GLOBAL MODEL EVALUATION BEGINS NOW -- global model fine-tuned on last set of train experiences of each specialised model!!!! #############")
        fine_tuned_global_model = fine_tune_aggregated_model(global_model, last_experience_train_loader,
                                                             fine_tune_epochs=3, lr=0.001, momentum=0.9,
                                                             weight_decay=5e-4)
        evaluate_global_specialist_model(fine_tuned_global_model, test_loader, original_to_aggregated_dict,
                                         "Evaluating FINE-TUNED global model on test_loader (i.e. on the ENTIRE TEST SET)")
        evaluate_global_specialist_model(fine_tuned_global_model, outdoors_loader, original_to_aggregated_dict,
                                         "Evaluating FINE-TUNED global model on outdoors_loader")
        evaluate_global_specialist_model(fine_tuned_global_model, nature_loader, original_to_aggregated_dict,
                                         "Evaluating FINE-TUNED global model on nature_loader")
        evaluate_global_specialist_model(fine_tuned_global_model, people_loader, original_to_aggregated_dict,
                                         "Evaluating FINE-TUNED global model on people_loader")
        evaluate_global_specialist_model(fine_tuned_global_model, objects_and_vehicles_loader,
                                         original_to_aggregated_dict,
                                         "Evaluating FINE-TUNED global model on objects_and_vehicles_loader")

    '''print("\n\n")
    evaluate_global_specialist_model(global_model, first_experience_test_loader, original_to_aggregated_dict,
                                     "Evaluating global model on first_experience_test_loader")
    evaluate_global_specialist_model(global_model, middle_experience_test_loader, original_to_aggregated_dict,
                                     "Evaluating global model on middle_experience_test_loader")
    evaluate_global_specialist_model(global_model, last_experience_train_loader, original_to_aggregated_dict,
                                     "Evaluating global model on last_experience_train_loader")'''