from typing import List, Dict, Tuple

from Config_Jetson import set_seed, set_device
set_seed()  # supposedly ensuring seed in split_validation_class_balanced since this method does not have a seed parameter when split_validation_class_balanced is used and instead pulls from the PyTorch Global Number Generator
DEVICE = set_device()
import torch
import torch.nn as nn
import pickle
from pathlib import Path
from ResNet20_DynamicModel_Jetson import ResNet20_DynamicModel
from Load_cifar100_Jetson import avl_test
from torch.utils.data import ConcatDataset, DataLoader
import torch.nn.functional as F
import os

VERBOSE = False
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

# Fixed expert ordering -- used by the lookup, training, and forward()
EXPERT_ORDER = ["outdoors", "nature", "people", "objects_and_vehicles"]
NUM_EXPERTS = len(EXPERT_ORDER)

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
    shuffle=False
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
first_experience_test_outdoors = DataLoader(
    combined_dataset_outdoors_first_experience_test,
    batch_size=32,
    shuffle=False
)
first_experience_test_nature = DataLoader(
    combined_dataset_nature_first_experience_test,
    batch_size=32,
    shuffle=False
)
first_experience_test_people = DataLoader(
    combined_dataset_people_first_experience_test,
    batch_size=32,
    shuffle=False
)
first_experience_test_objects_and_vehicles = DataLoader(
    combined_dataset_objects_and_vehicles_first_experience_test,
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
middle_experience_test_outdoors = DataLoader(
    combined_dataset_outdoors_middle_experience_test,
    batch_size=32,
    shuffle=False
)
middle_experience_test_nature = DataLoader(
    combined_dataset_nature_middle_experience_test,
    batch_size=32,
    shuffle=False
)
middle_experience_test_people = DataLoader(
    combined_dataset_people_middle_experience_test,
    batch_size=32,
    shuffle=False
)
middle_experience_test_objects_and_vehicles = DataLoader(
    combined_dataset_objects_and_vehicles_middle_experience_test,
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
last_experience_test_outdoors = DataLoader(
    combined_dataset_outdoors_last_experience_test,
    batch_size=32,
    shuffle=False
)
last_experience_test_nature = DataLoader(
    combined_dataset_nature_last_experience_test,
    batch_size=32,
    shuffle=False
)
last_experience_test_people = DataLoader(
    combined_dataset_people_last_experience_test,
    batch_size=32,
    shuffle=False
)
last_experience_test_objects_and_vehicles = DataLoader(
    combined_dataset_objects_and_vehicles_last_experience_test,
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


# Training the gating network
def train_gating_network(
        gate: nn.Module,
        loader: DataLoader,
        cifar_to_expert_lookup: torch.Tensor,
        epochs: int = 10,
        lr: float = 1e-3,
        momentum: float = 0.9,
        weight_decay: float = 5e-4,
        label_smoothing: float = 0.0,
        lr_schedule: str = "constant",
        epoch_callback=None,
        device="cuda:0",
) -> nn.Module:
    cifar_to_expert_lookup = cifar_to_expert_lookup.to(device)
    gate = gate.to(device)
    gate.train()

    optimizer = torch.optim.SGD(
        gate.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
    )
    criterion = nn.CrossEntropyLoss()
    #criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs) if lr_schedule == "cosine" else None

    for epoch in range(epochs):
        total_loss, total_correct, total_samples = 0.0, 0, 0

        for batch_data, batch_labels, *_ in loader:
            batch_data = batch_data.to(device)
            batch_labels = batch_labels.to(device)

            for bl in batch_labels:
                if bl.item() not in original_to_aggregated_dict.keys():
                    raise RuntimeError("Labels used in training gate are not known by any specialist model")

            expert_targets = cifar_to_expert_lookup[batch_labels]
            if (expert_targets < 0).any():
                bad = batch_labels[expert_targets < 0].unique().tolist()
                raise RuntimeError(
                    f"train_gating_network: CIFAR classes {bad} are not "
                    f"owned by any expert in {EXPERT_ORDER} -- check "
                    f"build_cifar_to_expert_lookup / your loaders."
                )

            optimizer.zero_grad()
            gate_logits = gate(batch_data)
            loss = criterion(gate_logits, expert_targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * expert_targets.size(0)
            total_correct += (gate_logits.argmax(dim=1) == expert_targets).sum().item()
            total_samples += expert_targets.size(0)

        if scheduler is not None:
            scheduler.step()
        avg_loss = total_loss / total_samples
        routing_acc = total_correct / total_samples * 100
        print(f"[Gate] Epoch {epoch + 1}/{epochs}  loss={avg_loss:.4f}  routing_acc={routing_acc:.2f}%")

    gate.eval()
    return gate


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
            gate: nn.Module = None,
            routing: str = "soft",  # "soft" (weighted sum) or "hard" (top-1)
            num_classes=45,
    ):
        super().__init__()

        self.outdoors = outdoors_model
        self.nature = nature_model
        self.people = people_model
        self.objects_and_vehicles = objects_and_vehicles_model

        self.outdoors_num_classes = outdoors_num_classes
        self.nature_num_classes = nature_num_classes
        self.people_num_classes = people_num_classes
        self.objects_num_classes = objects_num_classes

        self.num_classes = num_classes

        self.gate = gate
        assert routing in ("soft", "hard")
        self.routing = routing

        self.register_buffer("outdoors_indices", outdoors_indices.long())
        self.register_buffer("nature_indices", nature_indices.long())
        self.register_buffer("people_indices", people_indices.long())
        self.register_buffer("objects_and_vehicles_indices", objects_and_vehicles_indices.long())

    def forward(self, x):
        outdoors_logits = self.outdoors(x)[:, :self.outdoors_num_classes]
        nature_logits = self.nature(x)[:, :self.nature_num_classes]
        people_logits = self.people(x)[:, :self.people_num_classes]
        objects_logits = self.objects_and_vehicles(x)[:, :self.objects_num_classes]

        outdoors_probs = F.softmax(outdoors_logits, dim=1)
        nature_probs = F.softmax(nature_logits, dim=1)
        people_probs = F.softmax(people_logits, dim=1)
        objects_probs = F.softmax(objects_logits, dim=1)

        global_probs = outdoors_probs.new_zeros((x.size(0), self.num_classes))

        if self.gate is None:
            global_probs[:, self.outdoors_indices] = outdoors_probs
            global_probs[:, self.nature_indices] = nature_probs
            global_probs[:, self.people_indices] = people_probs
            global_probs[:, self.objects_and_vehicles_indices] = objects_probs
            return global_probs

        gate_logits = self.gate(x)
        gate_probs = F.softmax(gate_logits, dim=1)

        if self.routing == "hard":
            chosen_expert = gate_probs.argmax(dim=1)
            gate_weights = F.one_hot(chosen_expert, num_classes=NUM_EXPERTS).to(gate_probs.dtype)
        else:
            gate_weights = gate_probs

        outdoors_w = gate_weights[:, EXPERT_ORDER.index("outdoors")].unsqueeze(1)
        nature_w = gate_weights[:, EXPERT_ORDER.index("nature")].unsqueeze(1)
        people_w = gate_weights[:, EXPERT_ORDER.index("people")].unsqueeze(1)
        objects_w = gate_weights[:, EXPERT_ORDER.index("objects_and_vehicles")].unsqueeze(1)

        global_probs[:, self.outdoors_indices] = outdoors_probs * outdoors_w
        global_probs[:, self.nature_indices] = nature_probs * nature_w
        global_probs[:, self.people_indices] = people_probs * people_w
        global_probs[:, self.objects_and_vehicles_indices] = objects_probs * objects_w

        return global_probs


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


def build_local_to_global_indices_per_experience(
        model_name,
        new_to_original,
        num_subset_classes,
        global_offset,
        experience_mapping,
):
    """
    Convert:

        local specialist classifier index
                ↓
        original CIFAR-100 label
                ↓
        compact global index for THIS experience
        (global_offset .. global_offset + num_subset_classes - 1)

    Args:
        global_offset: first free global column for this expert
                       (= number of classes already claimed by
                       previously processed experts).
        experience_mapping: dict {cifar_class: global_idx} shared across
                            all experts of this experience; filled in place.

    Returns:
        LongTensor of shape [num_subset_classes]
        result[i] = global column for local classifier row i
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

        if cifar_class in experience_mapping:
            raise RuntimeError(
                f"{model_name}: CIFAR class {cifar_class} is already "
                f"claimed by another expert "
                f"(global {experience_mapping[cifar_class]})"
            )

        # CIFAR-100 class -> compact global index for this experience
        global_idx = global_offset + local_idx

        experience_mapping[cifar_class] = global_idx
        local_to_global.append(global_idx)

        print(
            f"local {local_idx:2d}"
            f" -> CIFAR {cifar_class:2d}"
            f" -> GLOBAL {global_idx:2d}"
        )

    local_to_global_tensor = torch.tensor(local_to_global, dtype=torch.long)
    print("local_to_global_tensor", local_to_global_tensor)

    return local_to_global_tensor

def resolve_model_path(model_dir, model_name):
    candidates = [f"{model_dir}{model_name}_model.pt",
                  f"{model_dir}final_{model_name}_model.pt"]
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"None of these exist: {candidates}")

def FORMERLY_aggregate_models_all_layers_with_feature_averaging(
        model_names: list,
        model_dir: Path,
        device: str = 'cuda:0'
) -> Tuple[nn.Module, Dict]:
    print("\n" + "=" * 80)
    print("COMPLETE MODEL AGGREGATION - ALL LAYERS WITH FEATURE AVERAGING")
    print("=" * 80 + "\n")

    model_dir = f"./training_scripts/re-running_experiments_specialised_models/" #model_dir = f"./re-running_experiments_specialised_models/"
    models = {}
    mappings = {}
    num_subset_classes = {}

    # Load all models and their mappings
    print("Step 1: Loading specialized models...")
    local_to_global_indices = {}
    classifier_size_experience = 0
    experience_mapping = {}  # {cifar_class: compact global idx} for this experience
    global_offset = 0
    for model_name in model_names:
        try:
            #state_dict = torch.load(f"{model_dir}final_{model_name}_model.pt", map_location=device)
            #print("Model:", f"{model_dir}final_{model_name}_model.pt")

            resolve_model_path(model_dir, model_name)
            # inside load_baselines:
            state_dict = torch.load(resolve_model_path(model_dir, model_name), map_location='cpu')#device) #mappings_metadata loads every expert’s full state_dict onto cuda:0 just to read linear.weight.shape. Use map_location="cpu" there.

            # Determine number of classes from classifier weight shape
            classifier_size = state_dict['linear.weight'].shape[0]
            print(f"classifier_size for {model_name}", classifier_size)
            model = ResNet20_DynamicModel(num_classes=classifier_size)
            model.load_state_dict(state_dict)
            models[model_name] = model
            #classifier_size_experience += classifier_size
            #print("classifier_size_experience", classifier_size_experience)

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

            local_to_global_indices[model_name] = build_local_to_global_indices_per_experience(
                model_name=model_name,
                new_to_original=mappings[model_name],
                num_subset_classes=num_subset_classes[model_name],
                global_offset=global_offset,
                experience_mapping=experience_mapping,
            )
            global_offset += num_subset_classes[model_name]

        except Exception as e:
            print(f"  ✗ Failed to load {model_name}: {e}")
            raise

        print(f"  ✓ Loaded {model_name}")
        print(f"    - Classifier size: {classifier_size}")
        print(f"    - CIFAR classes: {sorted(mappings[model_name].values())}")

    #cifar_to_expert_lookup = build_cifar_to_expert_lookup(mappings, EXPERT_ORDER)
    gate = ResNet20_DynamicModel(num_classes=NUM_EXPERTS)

    name0 = model_names[0].lower()
    if name0.startswith("experience_0"):
        gate_file = "gate_lwf_experience_0.pt"
        #gate_file = "gate_experience_0.pt"
    elif name0.startswith("experience_1"):
        gate_file = "gate_lwf_experience_1.pt"
        #gate_file = "gate_experience_1.pt"
    elif name0.startswith("final"):
        gate_file = "gate_lwf_final_experience.pt"
        #gate_file = "gate_final_experience.pt"
    else:
        raise ValueError(f"Can't infer gate checkpoint for {model_names[0]}")

    gate_path = os.path.join(model_dir, gate_file)
    if not os.path.exists(gate_path):
        raise FileNotFoundError(f"Gate checkpoint not found: {gate_path}")
    gate.load_state_dict(torch.load(gate_path, map_location=device))
    print(f"  ✓ Loaded gate from {gate_path}")

    global_model = GlobalSpecialistModel(
        outdoors_model=models[model_names[0]],#models["outdoors"],

        nature_model=models[model_names[1]],#models["nature"],

        people_model=models[model_names[2]], #models["people"],

        objects_and_vehicles_model=models[model_names[3]], #models["objects_and_vehicles"]

        outdoors_indices=(
            local_to_global_indices[model_names[0]] #local_to_global_indices["outdoors"]
        ),

        nature_indices=(
            local_to_global_indices[model_names[1]]#local_to_global_indices["nature"]
        ),

        people_indices=(
            local_to_global_indices[model_names[2]]#local_to_global_indices["people"]
        ),

        objects_and_vehicles_indices=(
            local_to_global_indices[model_names[3]]#local_to_global_indices["objects_and_vehicles"]
        ),

        outdoors_num_classes=(
            num_subset_classes[model_names[0]] #num_subset_classes["outdoors"]
        ),

        nature_num_classes=(
            num_subset_classes[model_names[1]] #
        ),

        people_num_classes=(
            num_subset_classes[model_names[2]] #num_subset_classes["people"]
        ),

        objects_num_classes=(
            num_subset_classes[model_names[3]] #num_subset_classes["objects_and_vehicles"]
        ),

        gate=gate,
        routing="soft",
        num_classes=global_offset  # == classifier_size_experience
    )
    return global_model, experience_mapping


def save_global_model(global_model: nn.Module,
                      output_path: Path,
                      save_model_path: str,
                      experience_mapping):

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    model_path = (output_path / save_model_path)

    checkpoint = {
        "model_state_dict": global_model.state_dict(),

        "config": {
            "outdoors_num_classes":
                global_model.outdoors_num_classes,

            "nature_num_classes":
                global_model.nature_num_classes,

            "people_num_classes":
                global_model.people_num_classes,

            "objects_num_classes":
                global_model.objects_num_classes,

            "num_classes": global_model.num_classes,

            "routing": global_model.routing,

            "expert_order": list(EXPERT_ORDER),
        },

        "experience_mapping": experience_mapping  # original_to_aggregated_dict,
    }

    torch.save(checkpoint, model_path)

    print("=" * 80)
    print(f"Saved complete MoE checkpoint to {model_path}")
    print("=" * 80)


def evaluate_global_specialist_model_per_experience(
        global_model,
        loader,
        original_to_aggregated_dict: dict,
        output_message: str,
        device="cuda:0",
):
    global_model.to(device)
    global_model.eval()

    cifar_to_global = (
        build_cifar_to_global_lookup(
            original_to_aggregated_dict
        ).to(device)
    )

    total = 0
    correct = 0
    total_loss = 0.0
    total_known = 0

    with torch.no_grad():
        for batch_data, batch_labels, batch_task_ids in loader:
            batch_data = batch_data.to(device)
            batch_labels = batch_labels.to(device)

            # CIFAR label -> compact global index for this experience (-1 = not learned yet)
            global_targets = cifar_to_global[batch_labels]
            known = global_targets >= 0

            global_probs = global_model(batch_data)
            predictions = global_probs.argmax(dim=1)

            # unseen classes can never be predicted correctly -> count as wrong
            correct += (predictions[known] == global_targets[known]).sum().item()
            total += batch_labels.size(0)

            if known.any():
                loss = F.nll_loss(
                    torch.log(global_probs[known].clamp_min(1e-12)),
                    global_targets[known],
                    reduction="sum",
                )
                total_loss += loss.item()
                total_known += known.sum().item()

    accuracy = correct / total
    avg_loss = total_loss / max(total_known, 1)

    print(
        f"{output_message} --> Loss = {avg_loss:.6f} | Accuracy = {accuracy * 100:.2f}% [correct:{correct}, total:{total}. {correct} of {total} are correct]"
    )

# MAIN EXECUTION
def main(model_names: List,
         device="cuda:0"):
    """
    Complete pipeline MoE with gating network.
    """

    MODEL_DIR = Path("training_scripts/re-running_experiments_specialised_models")#MODEL_DIR = Path("re-running_experiments_specialised_models")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR = Path('training_scripts/re-running_experiments_specialised_models')#OUTPUT_DIR = Path('final_specialised_models')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    #DEVICE = set_device() #DEVICE = 'cuda:0'

    #model_names = ['outdoors', 'nature', 'people', 'objects_and_vehicles']

    try:

        global_model, experience_mapping = FORMERLY_aggregate_models_all_layers_with_feature_averaging(
            model_names=model_names,
            model_dir=MODEL_DIR,
            device="cuda:0"
        )

        name0 = model_names[0].lower()
        if name0.startswith("experience_0"):
            save_model_path = f"MoE_experience_0.pt"
            print(f"\n\n############# Saving EXPERIENCE 0 global model #############")
            evaluate_global_specialist_model_per_experience(global_model, first_experience_test_loader, experience_mapping,"Evaluating global model on first_experience_test_loader")
            #evaluate_global_specialist_model_per_experience(global_model, first_experience_test_outdoors,experience_mapping,"Evaluating global model on  first_experience_test_outdoors")
            #evaluate_global_specialist_model_per_experience(global_model, first_experience_test_nature,experience_mapping,"Evaluating global model on first_experience_test_nature")
            #evaluate_global_specialist_model_per_experience(global_model, first_experience_test_people,experience_mapping,"Evaluating global model on first_experience_test_people")
            #evaluate_global_specialist_model_per_experience(global_model, first_experience_test_objects_and_vehicles,experience_mapping,"Evaluating global model on first_experience_test_objects_and_vehicles")

        name0 = model_names[0].lower()
        if name0.startswith("experience_1"):
            save_model_path = f"MoE_experience_1.pt"
            print("\n\n############# Saving EXPERIENCE 1 global model #############")
            evaluate_global_specialist_model_per_experience(global_model, middle_experience_test_loader,experience_mapping,"Evaluating global model on middle_experience_test_loader")
            #evaluate_global_specialist_model_per_experience(global_model, middle_experience_test_outdoors,experience_mapping,"Evaluating global model on  middle_experience_test_outdoors")
            #evaluate_global_specialist_model_per_experience(global_model, middle_experience_test_nature,experience_mapping,"Evaluating global model on middle_experience_test_nature")
            #evaluate_global_specialist_model_per_experience(global_model, middle_experience_test_people,experience_mapping,"Evaluating global model on middle_experience_test_people")
            #evaluate_global_specialist_model_per_experience(global_model,middle_experience_test_objects_and_vehicles,experience_mapping,"Evaluating global model on middle_experience_test_objects_and_vehicles")

        if name0.startswith("final"):
            save_model_path = f"MoE_final_experience.pt"
            print("\n\n############# Saving final global model (all experiences) #############")
            evaluate_global_specialist_model_per_experience(global_model, test_loader, experience_mapping,"Evaluating global model on test_loader (i.e. on the ENTIRE TEST SET)")
            evaluate_global_specialist_model_per_experience(global_model, outdoors_loader, experience_mapping,"Evaluating global model on outdoors_loader")
            evaluate_global_specialist_model_per_experience(global_model, nature_loader, experience_mapping,"Evaluating global model on nature_loader")
            evaluate_global_specialist_model_per_experience(global_model, people_loader, experience_mapping,"Evaluating global model on people_loader")
            evaluate_global_specialist_model_per_experience(global_model, objects_and_vehicles_loader,experience_mapping,"Evaluating global model on objects_and_vehicles_loader")

            #print("\n\n############# Evaluating final global model on last_experiences #############")
            #evaluate_global_specialist_model_per_experience(global_model, last_experience_test_loader,experience_mapping,"Evaluating global model on last_experience_test_loader")
            #evaluate_global_specialist_model_per_experience(global_model, last_experience_test_outdoors,experience_mapping,"Evaluating global model on  last_experience_test_outdoors")
            #evaluate_global_specialist_model_per_experience(global_model, last_experience_test_nature,experience_mapping,"Evaluating global model on last_experience_test_nature")
            #evaluate_global_specialist_model_per_experience(global_model, last_experience_test_people,experience_mapping,"Evaluating global model on last_experience_test_people")
            #evaluate_global_specialist_model_per_experience(global_model,last_experience_test_objects_and_vehicles,experience_mapping,"Evaluating global model on last_experience_test_objects_and_vehicles")

            #print("\n\n############# Evaluating final global model on each experience #############")
            evaluate_global_specialist_model_per_experience(global_model, first_experience_test_loader,experience_mapping,"Evaluating global model on first_experience_test_loader")
            evaluate_global_specialist_model_per_experience(global_model, middle_experience_test_loader,experience_mapping,"Evaluating global model on middle_experience_test_loader")
            evaluate_global_specialist_model_per_experience(global_model, last_experience_test_loader,experience_mapping,"Evaluating global model on last_experience_test_loader")

        # Save
        output_path = Path(OUTPUT_DIR)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save model weights
        save_global_model(global_model, output_path, save_model_path, experience_mapping)

        return global_model

    except Exception as e:
        print(f"\n✗ MoE with gating network pipeline failed: {e}")
        raise


if __name__ == '__main__':
    print("GLOBAL MODEL EXPERIENCE 0 -- global_model_experience_0\n")
    global_model_experience_0 = main(model_names = ['Experience_0_outdoors', 'Experience_0_nature', 'Experience_0_people', 'Experience_0_objects_and_vehicles'], device="cuda:0")
    print("GLOBAL MODEL EXPERIENCE 1 -- global_model_experience_1\n")
    global_model_experience_1 = main(model_names = ['Experience_1_outdoors', 'Experience_1_nature', 'Experience_1_people', 'Experience_1_objects_and_vehicles'], device="cuda:0")
    print("GLOBAL MODEL FINAL EXPERIENCE -- global_model_experience_2\n")
    global_model_experience_2 = main(model_names = ['final_outdoors', 'final_nature', 'final_people', 'final_objects_and_vehicles'], device="cuda:0")



    '''gate = ResNet20_DynamicModel(num_classes=NUM_EXPERTS)
    gate_file = "gate_lwf_experience_0.pt"
    gate_path = os.path.join(model_dir, gate_file)
    gate.load_state_dict(torch.load(gate_path, map_location=device))
    print("\nGATE for Experience 0, evaluation on first_experience_test_loader")
    eval_gating_network(gate_file, first_experience_test_loader,experience_0_gate_cifar_to_expert_lookup, "cuda:0")

    gate_file = "gate_lwf_experience_1.pt"
    gate_path = os.path.join(model_dir, gate_file)
    gate.load_state_dict(torch.load(gate_path, map_location=device))
    print("\nGATE for Experience 1, evaluation on middle_experience_test_loader")
    eval_gating_network(gate_file, middle_experience_test_loader,experience_1_gate_cifar_to_expert_lookup,"cuda:0")
    print("\nGATE for Experience 1, evaluation on first_experience_test_loader")
    eval_gating_network(gate_file, first_experience_test_loader,experience_1_gate_cifar_to_expert_lookup, "cuda:0")

    gate_file = "gate_lwf_final_experience.pt"
    gate_path = os.path.join(model_dir, gate_file)
    gate.load_state_dict(torch.load(gate_path, map_location=device))
    print("\nGATE for Final experience, evaluation on last_experience_test_loader")
    eval_gating_network(gate_file, last_experience_test_loader,final_experience_gate_cifar_to_expert_lookup,"cuda:0")
    print("\nGATE for Final experience, evaluation on middle_experience_test_loader")
    eval_gating_network(gate_file, middle_experience_test_loader,final_experience_gate_cifar_to_expert_lookup,"cuda:0")
    print("\nGATE for Final experience, evaluation on first_experience_test_loader")
    eval_gating_network(gate_file, first_experience_test_loader,final_experience_gate_cifar_to_expert_lookup,"cuda:0")
    print("\nGATE for Final experience, evaluation on test_loader (i.e. ENTIRE TEST SET")
    eval_gating_network(gate_file, test_loader,final_experience_gate_cifar_to_expert_lookup,"cuda:0")'''