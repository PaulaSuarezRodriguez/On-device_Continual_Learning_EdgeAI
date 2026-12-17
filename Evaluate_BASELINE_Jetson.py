from Config_Jetson import set_seed
set_seed()  # supposedly ensuring seed in split_validation_class_balanced since this method does not have a seed parameter when split_validation_class_balanced is used and instead pulls from the PyTorch Global Number Generator
import torch.nn as nn
import pickle
from typing import Dict, Tuple
from ResNet20_DynamicModel_Jetson import ResNet20_DynamicModel
############ Imports for Evaluating: ##############################################################################################################################################
from MoE_pipeline_Jetson import \
    outdoors_specialised_models_test_stream_class_il, outdoors_specialised_models_train_stream_class_il, \
    outdoors_specialised_models_val_stream_class_il, nature_specialised_models_test_stream_class_il, nature_specialised_models_train_stream_class_il, \
    nature_specialised_models_val_stream_class_il, people_specialised_models_test_stream_class_il, people_specialised_models_train_stream_class_il, \
    people_specialised_models_val_stream_class_il, objects_and_vehicles_specialised_models_test_stream_class_il, \
    objects_and_vehicles_specialised_models_train_stream_class_il, \
    objects_and_vehicles_specialised_models_val_stream_class_il
from Load_cifar100_Jetson import  avl_test

from training_scripts.Train_Gate_LwF_Jetson import lwf_gate_test_stream_class_il

global_model_lwf_baseline_test_stream_class_il = lwf_gate_test_stream_class_il
global_model_naive_baseline_test_stream_class_il = lwf_gate_test_stream_class_il

from torch.utils.data import ConcatDataset, DataLoader
import torch.nn.functional as F
import torch
import os

VERBOSE = False

# ============================================================================
# PHASE 4: EVALUATION
# ============================================================================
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
    shuffle=False  # True
)
outdoors_val_loader = DataLoader(
    combined_dataset_outdoors_val,
    batch_size=32,
    shuffle=False
)
nature_val_loader = DataLoader(
    combined_dataset_nature_val,
    batch_size=32,
    shuffle=False
)
people_val_loader = DataLoader(
    combined_dataset_people_val,
    batch_size=32,
    shuffle=False
)
objects_and_vehicles_val_loader = DataLoader(
    combined_dataset_objects_and_vehicles_val,
    batch_size=32,
    shuffle=False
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


def map_targets(class_to_idx_new, labels_tensor):
    targets_tensor = torch.tensor([class_to_idx_new[int(element.item())] for element in labels_tensor],
                                  device=labels_tensor.device,
                                  dtype=torch.long
                                  )
    return targets_tensor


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
        global 43-class index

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

        # STEP 1:
        # local specialist index -> CIFAR-100 class
        cifar_class = new_to_original[local_idx]

        if cifar_class not in original_to_aggregated_dict:
            raise RuntimeError(
                f"{model_name}: CIFAR class {cifar_class} "
                "is not present in the global 43-class mapping"
            )

        # STEP 2:
        # CIFAR-100 class -> global 0..42 index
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


def resolve_model_path(model_dir, model_name):
    candidates = [f"{model_dir}{model_name}_model.pt",
                  f"{model_dir}final_{model_name}_model.pt"]
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"None of these exist: {candidates}")

def load_baselines(
        model_names: list,
        model_dir: str,
        device: str = 'cuda:0'
) -> Tuple[nn.Module, Dict]:
    models = {}
    mappings = {}
    num_subset_classes = {}

    print("Step 1: Loading BASELINES...")
    local_to_global_indices = {}
    for model_name in model_names:
        try:
            '''if "BASELINE" not in model_name and "Experience" not in model_name:  # if "BASELINE" not in model_name:
                state_dict = torch.load(f"{model_dir}final_{model_name}_model.pt", map_location=device)
            if "BASELINE" in model_name and "Experience" not in model_name:  # else:
                state_dict = torch.load(f"{model_dir}{model_name}_model.pt", map_location=device)
            if "BASELINE" not in model_name and "Experience" in model_name:
                state_dict = torch.load(f"{model_dir}{model_name}_model.pt", map_location=device)
            if "BASELINE" in model_name and "Experience" in model_name:
                state_dict = torch.load(f"{model_dir}{model_name}_model.pt", map_location=device)'''

            resolve_model_path(model_dir, model_name)

            # inside load_baselines:
            state_dict = torch.load(resolve_model_path(model_dir, model_name), map_location=device)

            # Determine number of classes from classifier weight shape
            classifier_size = state_dict['linear.weight'].shape[0]
            print(f"classifier_size for {model_name}", classifier_size)
            model = ResNet20_DynamicModel(num_classes=classifier_size)
            model.load_state_dict(state_dict)
            models[model_name] = model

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

        class_to_idx_new = metadata['class_to_idx_new']

        return model, class_to_idx_new


def evaluate_baseline_vs_specialist(
        model,
        loader,
        class_to_idx_new: dict,
        output_message: str,
        device="cpu",
):
    model.eval()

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
            # Original CIFAR label -> global 0..42
            # -----------------------------------------
            targets = map_targets(class_to_idx_new, batch_labels)

            # -----------------------------------------
            # One task-agnostic global forward pass
            # -----------------------------------------

            logits = model(batch_data)

            # -----------------------------------------
            # Loss
            # -----------------------------------------

            loss = F.cross_entropy(
                logits,
                targets,
            )

            # -----------------------------------------
            # Prediction
            # -----------------------------------------

            predictions = logits.argmax(
                dim=1
            )

            batch_size = batch_labels.size(0)

            total_loss += (
                    loss.item() * batch_size
            )

            correct += (
                    predictions == targets
            ).sum().item()

            total += batch_size

    accuracy = correct / total

    avg_loss = total_loss / total

    print(
        f"{output_message} --> Loss = {avg_loss:.6f} | Accuracy = {accuracy * 100:.2f}%"
    )


# MAIN EXECUTION

def main(MODEL_DIR, DEVICE, model_names):
    try:
        model, class_to_idx_new = load_baselines(
            model_names=model_names,
            model_dir=MODEL_DIR,
            device=DEVICE
        )

        return model, class_to_idx_new

    except Exception as e:
        print(f"\nMain execution of Evaluate_BASELINE failed: {e}")
        raise


if __name__ == '__main__':

    MODEL_DIR_BASELINE = f"./baseline_training_scripts/re-running_experiments_specialised_models_BASELINE/"  # MODEL_DIR = Path(f"./final_specialised_models") #MODEL_DIR = Path('./final_specialised_models')
    DEVICE_BASELINE = 'cuda:0'
    model_names_BASELINE = ['NAIVE_BASELINE_outdoors']
    baseline, class_to_idx_new_baseline = main(MODEL_DIR_BASELINE, DEVICE_BASELINE, model_names_BASELINE)

    MODEL_DIR_batch_learning = f"./baseline_training_scripts/re-running_experiments_specialised_models_BASELINE/"  # MODEL_DIR = Path(f"./final_specialised_models") #MODEL_DIR = Path('./final_specialised_models')
    DEVICE_batch_learning = 'cuda:0'
    model_names_batch_learning = ['batch_learning_baseline_outdoors']
    batch_learning, class_to_idx_new_batch_learning = main(
        MODEL_DIR_batch_learning, DEVICE_batch_learning,
        model_names_batch_learning)

    MODEL_DIR_final_specialised = f"./training_scripts/re-running_experiments_specialised_models/" #f"./training_scripts/re-running_experiments_specialised_models/"  # MODEL_DIR = Path(f"./final_specialised_models") #MODEL_DIR = Path('./final_specialised_models')
    DEVICE_final_specialised = 'cuda:0'
    model_names_final_specialised = ['final_outdoors']
    final_specialised_model, class_to_idx_new_final_specialised = main(MODEL_DIR_final_specialised,
                                                                       DEVICE_final_specialised,
                                                                       model_names_final_specialised)
    print(
        "############################# outdoors model --- baseline (outdoors model trained in standard supervised learning) vs final_specialised_outdoors_model: #############################")
    evaluate_baseline_vs_specialist(baseline, outdoors_loader, class_to_idx_new_baseline,
                                    "Evaluating BASELINE outdoors model on outdoors_loader")
    evaluate_baseline_vs_specialist(batch_learning, outdoors_loader,
                                    class_to_idx_new_batch_learning,
                                    "Evaluating batch_learning_baseline on outdoors_loader")
    evaluate_baseline_vs_specialist(final_specialised_model, outdoors_loader, class_to_idx_new_final_specialised,
                                    "Evaluating final_specialised_outdoors_model on outdoors_loader")
    print("\n\n")
    evaluate_baseline_vs_specialist(baseline, outdoors_loader, class_to_idx_new_baseline,
                                    "Evaluating NAIVE_BASELINE_outdoors on outdoors_loader")
    evaluate_baseline_vs_specialist(baseline, first_experience_test_outdoors, class_to_idx_new_baseline,
                                    "Evaluating NAIVE_BASELINE_outdoors on first_experience_test_outdoors")
    evaluate_baseline_vs_specialist(baseline, middle_experience_test_outdoors, class_to_idx_new_baseline,
                                    "Evaluating NAIVE_BASELINE_outdoors on middle_experience_test_outdoors")
    evaluate_baseline_vs_specialist(baseline, last_experience_test_outdoors, class_to_idx_new_baseline,
                                    "Evaluating NAIVE_BASELINE_outdoors on last_experience_test_outdoors")
    print("\n\n")
    evaluate_baseline_vs_specialist(batch_learning, outdoors_loader,
                                    class_to_idx_new_batch_learning,
                                    "Evaluating batch_learning_baseline_outdoors on outdoors_loader")
    evaluate_baseline_vs_specialist(batch_learning, first_experience_test_outdoors,
                                    class_to_idx_new_batch_learning,
                                    "Evaluating batch_learning_baseline_outdoors on first_experience_test_outdoors")
    evaluate_baseline_vs_specialist(batch_learning, middle_experience_test_outdoors,
                                    class_to_idx_new_batch_learning,
                                    "Evaluating batch_learning_baseline_outdoors on middle_experience_test_outdoors")
    evaluate_baseline_vs_specialist(batch_learning, last_experience_test_outdoors,
                                    class_to_idx_new_batch_learning,
                                    "Evaluating batch_learning_baseline_outdoors on last_experience_test_outdoors")

    print("\n")

    ###########################################################################################################################################################################################################################################

    MODEL_DIR_BASELINE = f"./baseline_training_scripts/re-running_experiments_specialised_models_BASELINE/"  # MODEL_DIR = Path(f"./final_specialised_models") #MODEL_DIR = Path('./final_specialised_models')
    DEVICE_BASELINE = 'cuda:0'
    model_names_BASELINE = ['NAIVE_BASELINE_nature']
    baseline, class_to_idx_new_baseline = main(MODEL_DIR_BASELINE, DEVICE_BASELINE, model_names_BASELINE)

    MODEL_DIR_batch_learning = f"./baseline_training_scripts/re-running_experiments_specialised_models_BASELINE/"  # MODEL_DIR = Path(f"./final_specialised_models") #MODEL_DIR = Path('./final_specialised_models')
    DEVICE_batch_learning = 'cuda:0'
    model_names_batch_learning = ['batch_learning_baseline_nature']
    batch_learning, class_to_idx_new_batch_learning = main(
        MODEL_DIR_batch_learning, DEVICE_batch_learning,
        model_names_batch_learning)

    MODEL_DIR_final_specialised = f"./training_scripts/re-running_experiments_specialised_models/" #f"./training_scripts/re-running_experiments_specialised_models/"  # MODEL_DIR = Path(f"./final_specialised_models") #MODEL_DIR = Path('./final_specialised_models')
    DEVICE_final_specialised = 'cuda:0'
    model_names_final_specialised = ['final_nature']
    final_specialised_model, class_to_idx_new_final_specialised = main(MODEL_DIR_final_specialised,
                                                                       DEVICE_final_specialised,
                                                                       model_names_final_specialised)
    print(
        "############################# nature model --- baseline (nature model trained in standard supervised learning) vs final_specialised_nature_model: #############################")
    evaluate_baseline_vs_specialist(baseline, nature_loader, class_to_idx_new_baseline,
                                    "Evaluating BASELINE nature model on nature_loader")
    evaluate_baseline_vs_specialist(batch_learning, nature_loader,
                                    class_to_idx_new_batch_learning,
                                    "Evaluating batch_learning_baseline on nature_loader")
    evaluate_baseline_vs_specialist(final_specialised_model, nature_loader, class_to_idx_new_final_specialised,
                                    "Evaluating final_specialised_nature_model on nature_loader")
    print("\n\n")
    evaluate_baseline_vs_specialist(baseline, nature_loader, class_to_idx_new_baseline,
                                    "Evaluating NAIVE_BASELINE_nature on nature_loader")
    evaluate_baseline_vs_specialist(baseline, first_experience_test_nature, class_to_idx_new_baseline,
                                    "Evaluating NAIVE_BASELINE_nature on first_experience_test_nature")
    evaluate_baseline_vs_specialist(baseline, middle_experience_test_nature, class_to_idx_new_baseline,
                                    "Evaluating NAIVE_BASELINE_nature on middle_experience_test_nature")
    evaluate_baseline_vs_specialist(baseline, last_experience_test_nature, class_to_idx_new_baseline,
                                    "Evaluating NAIVE_BASELINE_nature on last_experience_test_nature")
    print("\n\n")
    evaluate_baseline_vs_specialist(batch_learning, nature_loader,
                                    class_to_idx_new_batch_learning,
                                    "Evaluating batch_learning_baseline_nature on nature_loader")
    evaluate_baseline_vs_specialist(batch_learning, first_experience_test_nature,
                                    class_to_idx_new_batch_learning,
                                    "Evaluating batch_learning_baseline_nature on first_experience_test_nature")
    evaluate_baseline_vs_specialist(batch_learning, middle_experience_test_nature,
                                    class_to_idx_new_batch_learning,
                                    "Evaluating batch_learning_baseline_nature on middle_experience_test_nature")
    evaluate_baseline_vs_specialist(batch_learning, last_experience_test_nature,
                                    class_to_idx_new_batch_learning,
                                    "Evaluating batch_learning_baseline_nature on last_experience_test_nature")
    print("\n")
    ###########################################################################################################################################################################################################################################

    MODEL_DIR_BASELINE = f"./baseline_training_scripts/re-running_experiments_specialised_models_BASELINE/"  # MODEL_DIR = Path(f"./final_specialised_models") #MODEL_DIR = Path('./final_specialised_models')
    DEVICE_BASELINE = 'cuda:0'
    model_names_BASELINE = ['NAIVE_BASELINE_people']
    baseline, class_to_idx_new_baseline = main(MODEL_DIR_BASELINE, DEVICE_BASELINE, model_names_BASELINE)

    MODEL_DIR_batch_learning = f"./baseline_training_scripts/re-running_experiments_specialised_models_BASELINE/"  # MODEL_DIR = Path(f"./final_specialised_models") #MODEL_DIR = Path('./final_specialised_models')
    DEVICE_batch_learning = 'cuda:0'
    model_names_batch_learning = ['batch_learning_baseline_people']
    batch_learning, class_to_idx_new_batch_learning = main(
        MODEL_DIR_batch_learning, DEVICE_batch_learning,
        model_names_batch_learning)

    MODEL_DIR_final_specialised = f"./training_scripts/re-running_experiments_specialised_models/" #f"./training_scripts/re-running_experiments_specialised_models/"  # MODEL_DIR = Path(f"./final_specialised_models") #MODEL_DIR = Path('./final_specialised_models')
    DEVICE_final_specialised = 'cuda:0'
    model_names_final_specialised = ['final_people']
    final_specialised_model, class_to_idx_new_final_specialised = main(MODEL_DIR_final_specialised,
                                                                       DEVICE_final_specialised,
                                                                       model_names_final_specialised)
    print(
        "############################# people model --- baseline (people model trained in standard supervised learning) vs final_specialised_people_model: #############################")
    evaluate_baseline_vs_specialist(baseline, people_loader, class_to_idx_new_baseline,
                                    "Evaluating BASELINE people model on people_loader")
    evaluate_baseline_vs_specialist(batch_learning, people_loader,
                                    class_to_idx_new_batch_learning,
                                    "Evaluating batch_learning_baseline on people_loader")
    evaluate_baseline_vs_specialist(final_specialised_model, people_loader, class_to_idx_new_final_specialised,
                                    "Evaluating final_specialised_people_model on people_loader")
    print("\n\n")
    evaluate_baseline_vs_specialist(baseline, people_loader, class_to_idx_new_baseline,
                                    "Evaluating NAIVE_BASELINE_people on people_loader")
    evaluate_baseline_vs_specialist(baseline, first_experience_test_people, class_to_idx_new_baseline,
                                    "Evaluating NAIVE_BASELINE_people on first_experience_test_people")
    evaluate_baseline_vs_specialist(baseline, middle_experience_test_people, class_to_idx_new_baseline,
                                    "Evaluating NAIVE_BASELINE_people on middle_experience_test_people")
    evaluate_baseline_vs_specialist(baseline, last_experience_test_people, class_to_idx_new_baseline,
                                    "Evaluating NAIVE_BASELINE_people on last_experience_test_people")
    print("\n\n")
    evaluate_baseline_vs_specialist(batch_learning, people_loader,
                                    class_to_idx_new_batch_learning,
                                    "Evaluating batch_learning_baseline_people on people_loader")
    evaluate_baseline_vs_specialist(batch_learning, first_experience_test_people,
                                    class_to_idx_new_batch_learning,
                                    "Evaluating batch_learning_baseline_people on first_experience_test_people")
    evaluate_baseline_vs_specialist(batch_learning, middle_experience_test_people,
                                    class_to_idx_new_batch_learning,
                                    "Evaluating batch_learning_baseline_people on middle_experience_test_people")
    evaluate_baseline_vs_specialist(batch_learning, last_experience_test_people,
                                    class_to_idx_new_batch_learning,
                                    "Evaluating batch_learning_baseline_people on last_experience_test_people")
    print("\n")

    ###########################################################################################################################################################################################################################################

    MODEL_DIR_BASELINE = f"./baseline_training_scripts/re-running_experiments_specialised_models_BASELINE/"  # MODEL_DIR = Path(f"./final_specialised_models") #MODEL_DIR = Path('./final_specialised_models')
    DEVICE_BASELINE = 'cuda:0'
    model_names_BASELINE = ['NAIVE_BASELINE_objects_and_vehicles']
    baseline, class_to_idx_new_baseline = main(MODEL_DIR_BASELINE, DEVICE_BASELINE, model_names_BASELINE)

    MODEL_DIR_batch_learning = f"./baseline_training_scripts/re-running_experiments_specialised_models_BASELINE/"  # MODEL_DIR = Path(f"./final_specialised_models") #MODEL_DIR = Path('./final_specialised_models')
    DEVICE_batch_learning = 'cuda:0'
    model_names_batch_learning = ['batch_learning_baseline_objects_and_vehicles']
    batch_learning, class_to_idx_new_batch_learning = main(
        MODEL_DIR_batch_learning, DEVICE_batch_learning,
        model_names_batch_learning)

    MODEL_DIR_final_specialised = f"./training_scripts/re-running_experiments_specialised_models/" #f"./training_scripts/re-running_experiments_specialised_models/"  # MODEL_DIR = Path(f"./final_specialised_models") #MODEL_DIR = Path('./final_specialised_models')
    DEVICE_final_specialised = 'cuda:0'
    model_names_final_specialised = ['final_objects_and_vehicles']
    final_specialised_model, class_to_idx_new_final_specialised = main(MODEL_DIR_final_specialised,
                                                                       DEVICE_final_specialised,
                                                                       model_names_final_specialised)
    print(
        "############################# objects_and_vehicles model --- baseline (objects_and_vehicles model trained in standard supervised learning) vs final_specialised_objects_and_vehicles_model: #############################")
    evaluate_baseline_vs_specialist(baseline, objects_and_vehicles_loader, class_to_idx_new_baseline,
                                    "Evaluating NAIVE BASELINE objects_and_vehicles model on objects_and_vehicles_loader")
    evaluate_baseline_vs_specialist(batch_learning, objects_and_vehicles_loader,
                                    class_to_idx_new_batch_learning,
                                    "Evaluating batch_learning_baseline on objects_and_vehicles_loader")
    evaluate_baseline_vs_specialist(final_specialised_model, objects_and_vehicles_loader,
                                    class_to_idx_new_final_specialised,
                                    "Evaluating final_specialised_objects_and_vehicles_model on objects_and_vehicles_loader")

    print("\n\n")
    evaluate_baseline_vs_specialist(baseline, objects_and_vehicles_loader, class_to_idx_new_baseline,
                                    "Evaluating NAIVE_BASELINE_objects_and_vehicles on objects_and_vehicles_loader")
    evaluate_baseline_vs_specialist(baseline, first_experience_test_objects_and_vehicles, class_to_idx_new_baseline,
                                    "Evaluating NAIVE_BASELINE_objects_and_vehicles on first_experience_test_objects_and_vehicles")
    evaluate_baseline_vs_specialist(baseline, middle_experience_test_objects_and_vehicles, class_to_idx_new_baseline,
                                    "Evaluating NAIVE_BASELINE_objects_and_vehicles on middle_experience_test_objects_and_vehicles")
    evaluate_baseline_vs_specialist(baseline, last_experience_test_objects_and_vehicles, class_to_idx_new_baseline,
                                    "Evaluating NAIVE_BASELINE_objects_and_vehicles on last_experience_test_objects_and_vehicles")
    print("\n\n")
    evaluate_baseline_vs_specialist(batch_learning, objects_and_vehicles_loader,
                                    class_to_idx_new_batch_learning,
                                    "Evaluating batch_learning_baseline_objects_and_vehicles on objects_and_vehicles_loader")
    evaluate_baseline_vs_specialist(batch_learning, first_experience_test_objects_and_vehicles,
                                    class_to_idx_new_batch_learning,
                                    "Evaluating batch_learning_baseline_objects_and_vehicles on first_experience_test_objects_and_vehicles")
    evaluate_baseline_vs_specialist(batch_learning, middle_experience_test_objects_and_vehicles,
                                    class_to_idx_new_batch_learning,
                                    "Evaluating batch_learning_baseline_objects_and_vehicles on middle_experience_test_objects_and_vehicles")
    evaluate_baseline_vs_specialist(batch_learning, last_experience_test_objects_and_vehicles,
                                    class_to_idx_new_batch_learning,
                                    "Evaluating batch_learning_baseline_objects_and_vehicles on last_experience_test_objects_and_vehicles")
    print("\n")

    ###########################################################################################################################################################################################################################################
    MODEL_DIR_BASELINE = f"./baseline_training_scripts/re-running_experiments_specialised_models_BASELINE/"  # MODEL_DIR = Path(f"./final_specialised_models") #MODEL_DIR = Path('./final_specialised_models')
    DEVICE_BASELINE = 'cuda:0'
    model_names_BASELINE = ['BASELINE_batch_learning_global']
    baseline, class_to_idx_new_baseline = main(MODEL_DIR_BASELINE, DEVICE_BASELINE, model_names_BASELINE)

    MODEL_DIR_BASELINE_naive = f"./baseline_training_scripts/re-running_experiments_specialised_models_BASELINE/"  # MODEL_DIR = Path(f"./final_specialised_models") #MODEL_DIR = Path('./final_specialised_models')
    DEVICE_BASELINE_naive = 'cuda:0'
    model_names_BASELINE_naive = ['NAIVE_BASELINE_global']
    baseline_naive, class_to_idx_new_baseline_naive = main(MODEL_DIR_BASELINE_naive, DEVICE_BASELINE_naive, model_names_BASELINE_naive)

    MODEL_DIR_BASELINE_naive_2 = f"./baseline_training_scripts/re-running_experiments_specialised_models_BASELINE/"  # MODEL_DIR = Path(f"./final_specialised_models") #MODEL_DIR = Path('./final_specialised_models')
    DEVICE_BASELINE_naive_2 = 'cuda:0'
    model_names_BASELINE_naive_2 = ['NAIVE_BASELINE_global']
    baseline_naive_2, class_to_idx_new_baseline_naive_2 = main(MODEL_DIR_BASELINE_naive_2, DEVICE_BASELINE_naive_2,
                                                               model_names_BASELINE_naive_2)

    MODEL_DIR_BASELINE_lwf_CORRECTED_2 = f"./baseline_training_scripts/re-running_experiments_specialised_models_BASELINE/"  # MODEL_DIR = Path(f"./final_specialised_models") #MODEL_DIR = Path('./final_specialised_models')
    DEVICE_BASELINE_lwf_CORRECTED_2 = 'cuda:0'
    model_names_BASELINE_lwf_CORRECTED_2 = ['lwf_BASELINE_global']
    baseline_lwf_CORRECTED_2, class_to_idx_new_baseline_lwf_CORRECTED_2 = main(MODEL_DIR_BASELINE_lwf_CORRECTED_2,
                                                                               DEVICE_BASELINE_lwf_CORRECTED_2,
                                                                               model_names_BASELINE_lwf_CORRECTED_2)

    print(
        "############################# BASELINE_batch_learning_global (global model trained in standard supervised learning) vs NAIVE_BASELINE_global vs lwf_baseline_global: #############################")
    evaluate_baseline_vs_specialist(baseline, test_loader, class_to_idx_new_baseline,
                                    "Evaluating BASELINE_batch_learning_global on test_loader")
    evaluate_baseline_vs_specialist(baseline, outdoors_loader, class_to_idx_new_baseline,
                                    "Evaluating BASELINE_batch_learning_global on outdoors_loader")
    evaluate_baseline_vs_specialist(baseline, nature_loader, class_to_idx_new_baseline,
                                    "Evaluating BASELINE_batch_learning_global on nature_loader")
    evaluate_baseline_vs_specialist(baseline, people_loader, class_to_idx_new_baseline,
                                    "Evaluating BASELINE_batch_learning_global on people_loader")
    evaluate_baseline_vs_specialist(baseline, objects_and_vehicles_loader, class_to_idx_new_baseline,
                                    "Evaluating BASELINE_batch_learning_global on objects_and_vehicles_loader")

    print("\n")
    evaluate_baseline_vs_specialist(baseline, last_experience_test_loader,
                                    class_to_idx_new_baseline,
                                    "Evaluating BASELINE_batch_learning_global on last_experience_test_loader")
    evaluate_baseline_vs_specialist(baseline, last_experience_test_outdoors,
                                    class_to_idx_new_baseline,
                                    "Evaluating BASELINE_batch_learning_global on last_experience_test_outdoors")
    evaluate_baseline_vs_specialist(baseline, last_experience_test_nature,
                                    class_to_idx_new_baseline,
                                    "Evaluating BASELINE_batch_learning_global on last_experience_test_nature")
    evaluate_baseline_vs_specialist(baseline, last_experience_test_people,
                                    class_to_idx_new_baseline,
                                    "Evaluating BASELINE_batch_learning_global on last_experience_test_people")
    evaluate_baseline_vs_specialist(baseline, last_experience_test_objects_and_vehicles,
                                    class_to_idx_new_baseline,
                                    "Evaluating BASELINE_batch_learning_global on last_experience_test_objects_and_vehicles")

    print("\n")
    evaluate_baseline_vs_specialist(baseline, middle_experience_test_loader,
                                    class_to_idx_new_baseline,
                                    "Evaluating BASELINE_batch_learning_global on middle_experience_test_loader")
    evaluate_baseline_vs_specialist(baseline, middle_experience_test_outdoors,
                                    class_to_idx_new_baseline,
                                    "Evaluating BASELINE_batch_learning_global on middle_experience_test_outdoors")
    evaluate_baseline_vs_specialist(baseline, middle_experience_test_nature,
                                    class_to_idx_new_baseline,
                                    "Evaluating BASELINE_batch_learning_global on middle_experience_test_nature")
    evaluate_baseline_vs_specialist(baseline, middle_experience_test_people,
                                    class_to_idx_new_baseline,
                                    "Evaluating BASELINE_batch_learning_global on middle_experience_test_people")
    evaluate_baseline_vs_specialist(baseline, middle_experience_test_objects_and_vehicles,
                                    class_to_idx_new_baseline,
                                    "Evaluating BASELINE_batch_learning_global on middle_experience_test_objects_and_vehicles")

    print("\n")
    evaluate_baseline_vs_specialist(baseline, first_experience_test_loader,
                                    class_to_idx_new_baseline,
                                    "Evaluating BASELINE_batch_learning_global on first_experience_test_loader")
    evaluate_baseline_vs_specialist(baseline, first_experience_test_outdoors,
                                    class_to_idx_new_baseline,
                                    "Evaluating BASELINE_batch_learning_global on first_experience_test_outdoors")
    evaluate_baseline_vs_specialist(baseline, first_experience_test_nature,
                                    class_to_idx_new_baseline,
                                    "Evaluating BASELINE_batch_learning_global on first_experience_test_nature")
    evaluate_baseline_vs_specialist(baseline, first_experience_test_people,
                                    class_to_idx_new_baseline,
                                    "Evaluating BASELINE_batch_learning_global on first_experience_test_people")
    evaluate_baseline_vs_specialist(baseline, first_experience_test_objects_and_vehicles,
                                    class_to_idx_new_baseline,
                                    "Evaluating BASELINE_batch_learning_global on first_experience_test_objects_and_vehicles")


    print("\n")
    evaluate_baseline_vs_specialist(baseline_naive_2, test_loader, class_to_idx_new_baseline_naive_2,
                                    "Evaluating NAIVE_BASELINE_global_2 on test_loader")
    evaluate_baseline_vs_specialist(baseline_naive_2, outdoors_loader, class_to_idx_new_baseline_naive_2,
                                    "Evaluating NAIVE_BASELINE_global_2 on outdoors_loader")
    evaluate_baseline_vs_specialist(baseline_naive_2, nature_loader, class_to_idx_new_baseline_naive_2,
                                    "Evaluating NAIVE_BASELINE_global_2 on nature_loader")
    evaluate_baseline_vs_specialist(baseline_naive_2, people_loader, class_to_idx_new_baseline_naive_2,
                                    "Evaluating NAIVE_BASELINE_global_2 on people_loader")
    evaluate_baseline_vs_specialist(baseline_naive_2, objects_and_vehicles_loader, class_to_idx_new_baseline_naive_2,
                                    "Evaluating NAIVE_BASELINE_global_2 on objects_and_vehicles_loader")

    print("\n")  # global_model_lwf_baseline_test_stream_class_il
    global_model_naive_baseline_test_stream_last_experience = DataLoader(
        global_model_naive_baseline_test_stream_class_il[2].dataset, batch_size=32, shuffle=False)
    global_model_naive_baseline_test_stream_middle_experience = DataLoader(
        global_model_naive_baseline_test_stream_class_il[1].dataset, batch_size=32, shuffle=False)
    global_model_naive_baseline_test_stream_first_experience = DataLoader(
        global_model_naive_baseline_test_stream_class_il[0].dataset, batch_size=32, shuffle=False)

    evaluate_baseline_vs_specialist(baseline_naive_2, global_model_naive_baseline_test_stream_last_experience,
                                    class_to_idx_new_baseline_naive_2,
                                    "Evaluating NAIVE_BASELINE_global_2 on last_experience (global_model_naive_baseline_test_stream_class_il[2])")
    print("\n")
    evaluate_baseline_vs_specialist(baseline_naive_2, global_model_naive_baseline_test_stream_middle_experience,
                                    class_to_idx_new_baseline_naive_2,
                                    "Evaluating NAIVE_BASELINE_global_2 on middle_experience (global_model_naive_baseline_test_stream_class_il[1])")
    print("\n")
    evaluate_baseline_vs_specialist(baseline_naive_2, global_model_naive_baseline_test_stream_first_experience,
                                    class_to_idx_new_baseline_naive_2,
                                    "Evaluating NAIVE_BASELINE_global_2 on first_experience (global_model_naive_baseline_test_stream_class_il[0])")

    print("\n")
    evaluate_baseline_vs_specialist(baseline_lwf_CORRECTED_2, test_loader, class_to_idx_new_baseline_lwf_CORRECTED_2,
                                    "Evaluating lwf_baseline_global_CORRECTED_2 on test_loader")
    evaluate_baseline_vs_specialist(baseline_lwf_CORRECTED_2, outdoors_loader,
                                    class_to_idx_new_baseline_lwf_CORRECTED_2,
                                    "Evaluating lwf_baseline_global_CORRECTED_2 on outdoors_loader")
    evaluate_baseline_vs_specialist(baseline_lwf_CORRECTED_2, nature_loader, class_to_idx_new_baseline_lwf_CORRECTED_2,
                                    "Evaluating lwf_baseline_global_CORRECTED_2 on nature_loader")
    evaluate_baseline_vs_specialist(baseline_lwf_CORRECTED_2, people_loader, class_to_idx_new_baseline_lwf_CORRECTED_2,
                                    "Evaluating lwf_baseline_global_CORRECTED_2 on people_loader")
    evaluate_baseline_vs_specialist(baseline_lwf_CORRECTED_2, objects_and_vehicles_loader,
                                    class_to_idx_new_baseline_lwf_CORRECTED_2,
                                    "Evaluating lwf_baseline_global_CORRECTED_2 on objects_and_vehicles_loader")

    print("\n")  # global_model_lwf_baseline_test_stream_class_il
    global_model_lwf_baseline_test_stream_last_experience = DataLoader(
        global_model_lwf_baseline_test_stream_class_il[2].dataset, batch_size=32, shuffle=False)
    global_model_lwf_baseline_test_stream_middle_experience = DataLoader(
        global_model_lwf_baseline_test_stream_class_il[1].dataset, batch_size=32, shuffle=False)
    global_model_lwf_baseline_test_stream_first_experience = DataLoader(
        global_model_lwf_baseline_test_stream_class_il[0].dataset, batch_size=32, shuffle=False)

    evaluate_baseline_vs_specialist(baseline_lwf_CORRECTED_2, global_model_lwf_baseline_test_stream_last_experience,
                                    class_to_idx_new_baseline_lwf_CORRECTED_2,
                                    "Evaluating lwf_baseline_global_CORRECTED_2 on last_experience (global_model_lwf_baseline_test_stream_class_il[2])")

    print("\n")
    evaluate_baseline_vs_specialist(baseline_lwf_CORRECTED_2, global_model_lwf_baseline_test_stream_middle_experience,
                                    class_to_idx_new_baseline_lwf_CORRECTED_2,
                                    "Evaluating lwf_baseline_global_CORRECTED_2 on middle_experience (global_model_lwf_baseline_test_stream_class_il[1])")

    print("\n")
    evaluate_baseline_vs_specialist(baseline_lwf_CORRECTED_2, global_model_lwf_baseline_test_stream_first_experience,
                                    class_to_idx_new_baseline_lwf_CORRECTED_2,
                                    "Evaluating lwf_baseline_global_CORRECTED_2 on first_experience (global_model_lwf_baseline_test_stream_class_il[0])")

    MODEL_DIR_final_specialised = f"./training_scripts/re-running_experiments_specialised_models/" #f"./training_scripts/re-running_experiments_specialised_models/"  # MODEL_DIR = Path(f"./final_specialised_models") #MODEL_DIR = Path('./final_specialised_models')
    DEVICE_final_specialised = 'cuda:0'
    model_names_final_outdoors = ['final_outdoors']
    final_outdoors_model, class_to_idx_new_final_outdoors = main(MODEL_DIR_final_specialised,
                                                                 DEVICE_final_specialised,
                                                                 model_names_final_outdoors)

    model_names_final_nature = ['final_nature']
    final_nature_model, class_to_idx_new_final_nature = main(MODEL_DIR_final_specialised,
                                                             DEVICE_final_specialised,
                                                             model_names_final_nature)

    model_names_final_people = ['final_people']
    final_people_model, class_to_idx_new_final_people = main(MODEL_DIR_final_specialised,
                                                             DEVICE_final_specialised,
                                                             model_names_final_people)

    model_names_final_objects_and_vehicles = ['final_objects_and_vehicles']
    final_objects_and_vehicles_model, class_to_idx_new_final_objects_and_vehicles = main(MODEL_DIR_final_specialised,
                                                                                         DEVICE_final_specialised,
                                                                                         model_names_final_objects_and_vehicles)
    print(
        "\n\n############################# Every specialised model evaluated on its own test set: #############################")
    evaluate_baseline_vs_specialist(final_outdoors_model, outdoors_loader, class_to_idx_new_final_outdoors,
                                    "Evaluating final_specialised_outdoors_model on outdoors_loader")

    evaluate_baseline_vs_specialist(final_nature_model, nature_loader, class_to_idx_new_final_nature,
                                    "Evaluating final_specialised_nature_model on nature_loader")

    evaluate_baseline_vs_specialist(final_people_model, people_loader, class_to_idx_new_final_people,
                                    "Evaluating final_specialised_people_model on people_loader")

    evaluate_baseline_vs_specialist(final_objects_and_vehicles_model, objects_and_vehicles_loader,
                                    class_to_idx_new_final_objects_and_vehicles,
                                    "Evaluating final_specialised_objects_and_vehicles_model on objects_and_vehicles_loader")

    print(
        "\n\n############################# Every specialised model evaluated on its own VAL set: #############################")
    evaluate_baseline_vs_specialist(final_outdoors_model, outdoors_val_loader, class_to_idx_new_final_outdoors,
                                    "Evaluating final_specialised_outdoors_model on outdoors_val_loader")

    evaluate_baseline_vs_specialist(final_nature_model, nature_val_loader, class_to_idx_new_final_nature,
                                    "Evaluating final_specialised_nature_model on nature_val_loader")

    evaluate_baseline_vs_specialist(final_people_model, people_val_loader, class_to_idx_new_final_people,
                                    "Evaluating final_specialised_people_model on people_val_loader")

    evaluate_baseline_vs_specialist(final_objects_and_vehicles_model, objects_and_vehicles_val_loader,
                                    class_to_idx_new_final_objects_and_vehicles,
                                    "Evaluating final_specialised_objects_and_vehicles_model on objects_and_vehicles_val_loader")

    ##############################################################################################################################################################################################################################
    MODEL_DIR_final_specialised = f"./training_scripts/re-running_experiments_specialised_models/" #f"./training_scripts/re-running_experiments_specialised_models/"  # MODEL_DIR = Path(f"./final_specialised_models") #MODEL_DIR = Path('./final_specialised_models')
    DEVICE_final_specialised = 'cuda:0'
    model_names_final_outdoors = ['final_outdoors']
    final_outdoors_model, class_to_idx_new_final_outdoors = main(MODEL_DIR_final_specialised,
                                                                 DEVICE_final_specialised,
                                                                 model_names_final_outdoors)

    model_names_final_nature = ['final_nature']
    final_nature_model, class_to_idx_new_final_nature = main(MODEL_DIR_final_specialised,
                                                             DEVICE_final_specialised,
                                                             model_names_final_nature)

    model_names_final_people = ['final_people']
    final_people_model, class_to_idx_new_final_people = main(MODEL_DIR_final_specialised,
                                                             DEVICE_final_specialised,
                                                             model_names_final_people)

    model_names_final_objects_and_vehicles = ['final_objects_and_vehicles']
    final_objects_and_vehicles_model, class_to_idx_new_final_objects_and_vehicles = main(MODEL_DIR_final_specialised,
                                                                                         DEVICE_final_specialised,
                                                                                         model_names_final_objects_and_vehicles)
    print(
        "\n\n############################# Every specialised model evaluated on its own test set FOR EACH EXPERIENCE SEPARATELY: #############################")
    evaluate_baseline_vs_specialist(final_outdoors_model, outdoors_loader, class_to_idx_new_final_outdoors,
                                    "Evaluating final_specialised_outdoors_model on outdoors_loader")
    evaluate_baseline_vs_specialist(final_outdoors_model, first_experience_test_outdoors,
                                    class_to_idx_new_final_outdoors,
                                    "Evaluating final_specialised_outdoors_model on first_experience_test_outdoors")
    evaluate_baseline_vs_specialist(final_outdoors_model, middle_experience_test_outdoors,
                                    class_to_idx_new_final_outdoors,
                                    "Evaluating final_specialised_outdoors_model on middle_experience_test_outdoors")
    evaluate_baseline_vs_specialist(final_outdoors_model, last_experience_test_outdoors,
                                    class_to_idx_new_final_outdoors,
                                    "Evaluating final_specialised_outdoors_model on last_experience_test_outdoors")
    print("\n\n")
    evaluate_baseline_vs_specialist(final_nature_model, nature_loader, class_to_idx_new_final_nature,
                                    "Evaluating final_specialised_nature_model on nature_loader")
    evaluate_baseline_vs_specialist(final_nature_model, first_experience_test_nature, class_to_idx_new_final_nature,
                                    "Evaluating final_specialised_nature_model on first_experience_test_nature")
    evaluate_baseline_vs_specialist(final_nature_model, middle_experience_test_nature, class_to_idx_new_final_nature,
                                    "Evaluating final_specialised_nature_model on middle_experience_test_nature")
    evaluate_baseline_vs_specialist(final_nature_model, last_experience_test_nature, class_to_idx_new_final_nature,
                                    "Evaluating final_specialised_nature_model on last_experience_test_nature")
    print("\n\n")
    evaluate_baseline_vs_specialist(final_people_model, people_loader, class_to_idx_new_final_people,
                                    "Evaluating final_specialised_people_model on people_loader")
    evaluate_baseline_vs_specialist(final_people_model, first_experience_test_people, class_to_idx_new_final_people,
                                    "Evaluating final_specialised_people_model on first_experience_test_people")
    evaluate_baseline_vs_specialist(final_people_model, middle_experience_test_people, class_to_idx_new_final_people,
                                    "Evaluating final_specialised_people_model on middle_experience_test_people")
    evaluate_baseline_vs_specialist(final_people_model, last_experience_test_people, class_to_idx_new_final_people,
                                    "Evaluating final_specialised_people_model on last_experience_test_people")
    print("\n\n")
    evaluate_baseline_vs_specialist(final_objects_and_vehicles_model, objects_and_vehicles_loader,
                                    class_to_idx_new_final_objects_and_vehicles,
                                    "Evaluating final_specialised_objects_and_vehicles_model on objects_and_vehicles_loader")
    evaluate_baseline_vs_specialist(final_objects_and_vehicles_model, first_experience_test_objects_and_vehicles,
                                    class_to_idx_new_final_objects_and_vehicles,
                                    "Evaluating final_specialised_objects_and_vehicles_model on first_experience_test_objects_and_vehicles")
    evaluate_baseline_vs_specialist(final_objects_and_vehicles_model, middle_experience_test_objects_and_vehicles,
                                    class_to_idx_new_final_objects_and_vehicles,
                                    "Evaluating final_specialised_objects_and_vehicles_model on middle_experience_test_objects_and_vehicles")
    evaluate_baseline_vs_specialist(final_objects_and_vehicles_model, last_experience_test_objects_and_vehicles,
                                    class_to_idx_new_final_objects_and_vehicles,
                                    "Evaluating final_specialised_objects_and_vehicles_model on last_experience_test_objects_and_vehicles")
    ##############################################################################################################################################################################################################################
