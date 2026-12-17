import sys
from pathlib import Path
# Put the repository root on the import path so this script can import the modules at the root
# (Config_Jetson, Load_cifar100_Jetson, ...) and the scripts in the other folders, wherever it is run from.
REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from Config_Jetson import set_seed

set_seed()  # supposedly ensuring seed in split_validation_class_balanced since this method does not have a seed parameter when split_validation_class_balanced is used and instead pulls from the PyTorch Global Number Generator
from Config_Jetson import set_device

DEVICE = set_device()
from Config_Jetson import SEED
from avalanche.training.determinism.rng_manager import RNGManager

RNGManager.set_random_seeds(SEED)
from ResNet20_DynamicModel_Jetson import ResNet20_DynamicModel

import argparse
import copy
import json
import os.path
import time
from typing import (
    BinaryIO,
    IO,
    Union,
)
from typing_extensions import TypeAlias

FILE_LIKE: TypeAlias = Union[str, os.PathLike, BinaryIO, IO[bytes]]

import torch.optim as optim

# Imports from Evaluate_BASELINE
import torch.nn as nn
import pickle
from pathlib import Path

try:
    import optuna
except ImportError as err:
    raise ImportError("The hyperparameter search needs Optuna. Install it with: pip install optuna") from err
############ Imports for Evaluating: ##############################################################################################################################################

from training_scripts.Train_ResNet20_Outdoors_LwF import \
    outdoors_specialised_models_test_stream_class_il, outdoors_specialised_models_train_stream_class_il, \
    outdoors_specialised_models_val_stream_class_il, outdoors_specialised_models_train_subset
from training_scripts.Train_ResNet20_Nature_LwF import \
    nature_specialised_models_test_stream_class_il, nature_specialised_models_train_stream_class_il, \
    nature_specialised_models_val_stream_class_il, nature_specialised_models_train_subset
from training_scripts.Train_ResNet20_People_LwF import \
    people_specialised_models_test_stream_class_il, people_specialised_models_train_stream_class_il, \
    people_specialised_models_val_stream_class_il, people_specialised_models_train_subset
from training_scripts.Train_ResNet20_Objects_and_Vehicles_LwF import \
    objects_and_vehicles_specialised_models_test_stream_class_il, \
    objects_and_vehicles_specialised_models_train_stream_class_il, \
    objects_and_vehicles_specialised_models_val_stream_class_il, objects_and_vehicles_specialised_models_train_subset
from torch.utils.data import ConcatDataset, DataLoader
import torch

DEBUG = True
print(
    "\n\n\n################################ HERE BEGINS Global_model_batch_learning_BASELINE.py ################################ \n\n\n")

# =====================================================================================================================
# HYPERPARAMETER SEARCH SETTINGS
#
# How the search works:
#   1. Optuna (TPE sampler) proposes a configuration (lr, momentum, weight decay, batch size, label smoothing,
#      LR schedule). A fresh ResNet20 is trained on the TRAIN set with it.
#   2. After every epoch the model is scored on the VALIDATION set. The trial's score is its best validation
#      accuracy, and the weights from that epoch are kept.
#   3. Clearly unpromising trials are stopped early (pruned) to save compute.
#   4. The best trial's weights become the final model, saved to the same paths as before.
#   The TEST set is never touched during the search, so the test accuracy you report later stays unbiased.
#
# The study is stored in an SQLite file, so re-running the script resumes the search and adds more trials.
# Delete BASELINE_hpo_study.db to start a fresh search (do this if you change the search space).
#
# Command-line options (all optional):  --trials 30  --epochs 100  --patience 10
# Quick smoke test:                      python Global_model_BatchLearning_BASELINE.py --trials 2 --epochs 2
# =====================================================================================================================
NUM_CLASSES = 43
OUTPUT_DIR = Path("re-running_experiments_specialised_models_BASELINE")
STUDY_NAME = "BASELINE_batch_learning_global_hpo"
STUDY_STORAGE = f"sqlite:///{(OUTPUT_DIR / 'BASELINE_hpo_study.db').as_posix()}"
BEST_TRIAL_CHECKPOINT = OUTPUT_DIR / "BASELINE_hpo_best_trial.pt"

DEFAULT_N_TRIALS = 30  # configurations tried per run of the script
DEFAULT_MAX_EPOCHS = 100  # epoch cap per trial
DEFAULT_EARLY_STOP_PATIENCE = 10  # epochs without a validation-accuracy gain before a trial stops
PRUNER_STARTUP_TRIALS = 5  # trials that always run to completion before pruning starts
PRUNER_WARMUP_EPOCHS = 15  # epochs every trial gets before it can be pruned

# The configuration this script used before the search was added. It runs as the first trial, so the
# selected model is never worse (on validation accuracy) than what the original settings would give.
ORIGINAL_CONFIG = {
    "lr": 0.1,
    "momentum": 0.9,
    "weight_decay": 1e-4,
    "batch_size": 128,
    "label_smoothing": 0.0,
    "scheduler": "plateau",
    "lr_decay_factor": 0.1,
    "plateau_patience": 3,
}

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


def make_train_loader(batch_size):
    """Shuffled training loader for a given batch size (batch size is one of the tuned hyperparameters).

    The seeded generator gives every trial the same shuffling order, so trials differ only in their
    hyperparameters, not in data order.
    """
    generator = torch.Generator()
    generator.manual_seed(SEED)
    return DataLoader(
        combined_dataset_train,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )


train_loader = make_train_loader(batch_size=128)  # kept for scripts that import it; the search builds one per trial
print("print train_loader", train_loader)
print("print train_loader.dataset", train_loader.dataset)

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
    batch_size=256,  # larger than before only for speed: the model is in eval mode, so results are identical
    shuffle=False
)
print("print val_loader", val_loader)
print("print val_loader.dataset", val_loader.dataset)

# TEST DATASET: held out. It is NOT used during the hyperparameter search; evaluate the final model on it separately.
combined_dataset_outdoors_test = ConcatDataset([
    outdoors_specialised_models_test_stream_class_il[0].dataset,
    outdoors_specialised_models_test_stream_class_il[1].dataset,
    outdoors_specialised_models_test_stream_class_il[2].dataset,
])

combined_dataset_nature_test = ConcatDataset([
    nature_specialised_models_test_stream_class_il[0].dataset,
    nature_specialised_models_test_stream_class_il[1].dataset,
    nature_specialised_models_test_stream_class_il[2].dataset,
])

combined_dataset_people_test = ConcatDataset([
    people_specialised_models_test_stream_class_il[0].dataset,
    people_specialised_models_test_stream_class_il[1].dataset,
    people_specialised_models_test_stream_class_il[2].dataset,
])

combined_dataset_objects_and_vehicles_test = ConcatDataset([
    objects_and_vehicles_specialised_models_test_stream_class_il[0].dataset,
    objects_and_vehicles_specialised_models_test_stream_class_il[1].dataset,
    objects_and_vehicles_specialised_models_test_stream_class_il[2].dataset,
])

combined_dataset_test = ConcatDataset([
    combined_dataset_outdoors_test,
    combined_dataset_nature_test,
    combined_dataset_people_test,
    combined_dataset_objects_and_vehicles_test
])

test_loader = DataLoader(
    combined_dataset_test,
    batch_size=32,
    shuffle=False
)
print("print test_loader", test_loader)
print("print test_loader.dataset", test_loader.dataset)


def map_targets(batch_labels_tensor):
    """Map original fine labels to the 0..42 indices used by the global model.

    Call this on the CPU labels from the loader, then move the result to the device. Mapping on the CPU
    avoids one GPU sync per label, which adds up over many trials.
    """
    targets_tensor = torch.tensor([class_to_idx_new[int(fine_label)] for fine_label in batch_labels_tensor.tolist()],
                                  device=batch_labels_tensor.device,
                                  dtype=torch.long
                                  )
    return targets_tensor


def map_labels_expanding_classifier_benchmark(ds_list, class_to_idx_new=None):
    original_to_aggregated_dict = {17: 0, 12: 1, 33: 2, 23: 3, 49: 4, 37: 5,  # OUTDOORS
                                   51: 6, 47: 7, 0: 8, 54: 9, 53: 10, 52: 11, 59: 12, 57: 13, 56: 14,  # NATURE
                                   2: 15, 11: 16, 35: 17,  # PEOPLE
                                   16: 18, 13: 19, 10: 20, 9: 21, 8: 22, 5: 23, 58: 24, 48: 25, 41: 26, 40: 27, 39: 28,
                                   28: 29, 25: 30, 22: 31, 20: 32, 94: 33,  # OBJECTS_AND_VEHICLES
                                   90: 34, 89: 35, 87: 36, 86: 37, 85: 38, 84: 39, 81: 40, 69: 41, 61: 42}

    if class_to_idx_new is None:
        class_to_idx_new = {}

    for ds in ds_list:
        for fine_label in sorted(ds.targets):
            fine_label_item = fine_label
            if fine_label_item not in class_to_idx_new.keys() and fine_label_item in original_to_aggregated_dict.keys():
                class_to_idx_new[fine_label_item] = len(class_to_idx_new)

    return class_to_idx_new


class_to_idx_new = map_labels_expanding_classifier_benchmark(
    [outdoors_specialised_models_train_subset.dataset, nature_specialised_models_train_subset.dataset,
     people_specialised_models_train_subset.dataset, objects_and_vehicles_specialised_models_train_subset.dataset])
print("class_to_idx_new:", class_to_idx_new)


def new_to_original_creation(new_to_original=None):
    if new_to_original is None:
        new_to_original = {}

    for original_label, new_idx in class_to_idx_new.items():
        new_to_original[new_idx] = original_label
    return new_to_original


new_to_original = new_to_original_creation()
print("new_to_original:", new_to_original)


# =====================================================================================================================
# SEARCH SPACE
# =====================================================================================================================
def suggest_hyperparameters(trial):
    """Ranges are centred on standard ResNet20/CIFAR settings and all include the original configuration."""
    hp = {
        "lr": trial.suggest_float("lr", 1e-3, 0.3, log=True),
        "momentum": trial.suggest_float("momentum", 0.8, 0.99),
        "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
        "label_smoothing": trial.suggest_float("label_smoothing", 0.0, 0.2),
        "scheduler": trial.suggest_categorical("scheduler", ["plateau", "cosine"]),
    }
    if hp["scheduler"] == "plateau":
        # Only meaningful for the plateau schedule, so only sampled for it
        hp["lr_decay_factor"] = trial.suggest_float("lr_decay_factor", 0.1, 0.5)
        hp["plateau_patience"] = trial.suggest_int("plateau_patience", 2, 5)
    return hp


# =====================================================================================================================
# TRAINING / VALIDATION
# =====================================================================================================================
def train_one_config(hp, max_epochs, early_stop_patience, trial=None, device=DEVICE):
    """Train a fresh ResNet20 with one hyperparameter configuration.

    Model selection uses the validation set only: the weights from the epoch with the highest validation
    accuracy are restored before returning. If an Optuna trial is passed, validation accuracy is reported
    after every epoch so the pruner can stop unpromising trials.

    Returns (model, best_val_acc, best_epoch).
    """
    # Same seed for every trial: identical weight initialisation, so trials differ only in hyperparameters
    set_seed()
    RNGManager.set_random_seeds(SEED)

    model = ResNet20_DynamicModel(num_classes=NUM_CLASSES).to(device)
    print("Model is on:", next(model.parameters()).device)
    trial_train_loader = make_train_loader(hp["batch_size"])

    criterion = nn.CrossEntropyLoss(label_smoothing=hp["label_smoothing"])
    optimizer = optim.SGD(model.parameters(), lr=hp["lr"],
                          momentum=hp["momentum"], weight_decay=hp["weight_decay"])

    if hp["scheduler"] == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    else:
        # Lowers the LR when validation accuracy stops improving. Unlike the previous hand-written decay,
        # this actually updates the optimizer's learning rate.
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max",
                                                         factor=hp["lr_decay_factor"],
                                                         patience=hp["plateau_patience"])

    best_val_acc = -1.0
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(max_epochs):
        epoch_start = time.time()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels, batch_task_ids in trial_train_loader:
            images = images.to(device)
            labels = map_targets(labels).to(device)

            # Forward pass
            output = model(images)
            loss = criterion(output, labels)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Statistics
            running_loss += loss.item() * labels.size(0)
            correct += output.argmax(1).eq(labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = 100 * correct / total
        val_loss, val_acc = validate(model, val_loader, device=device)

        if hp["scheduler"] == "cosine":
            scheduler.step()
        else:
            scheduler.step(val_acc)
        current_lr = optimizer.param_groups[0]["lr"]

        print(f"Epoch {epoch + 1:3d}/{max_epochs} | lr {current_lr:.5f} | "
              f"train loss {train_loss:.4f} acc {train_acc:.2f}% | "
              f"val loss {val_loss:.4f} acc {val_acc:.2f}% | {time.time() - epoch_start:.0f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if trial is not None:
            trial.report(val_acc, step=epoch)
            if trial.should_prune():
                print(f"Trial {trial.number} pruned at epoch {epoch + 1} (val acc {val_acc:.2f}%).")
                raise optuna.TrialPruned()

        # Early stopping applies to the plateau schedule only. A cosine schedule is designed for a fixed number
        # of epochs; stopping it early would cut it off before the LR has annealed (the pruner still stops weak ones).
        if hp["scheduler"] == "plateau" and epochs_without_improvement >= early_stop_patience:
            print(f"Early stopping: no validation-accuracy gain for {early_stop_patience} epochs.")
            break

    model.load_state_dict(best_state)
    print(f"Best validation accuracy {best_val_acc:.2f}% at epoch {best_epoch}.")
    return model, best_val_acc, best_epoch


def validate(model, val_loader, criterion=None, device=DEVICE):
    """Validate on validation set. Returns (average loss, accuracy %).

    Uses plain cross-entropy by default (no label smoothing), so validation loss is comparable across trials.
    """
    if criterion is None:
        criterion = nn.CrossEntropyLoss()
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels, batch_task_ids in val_loader:
            images = images.to(device)
            labels = map_targets(labels).to(device)

            output = model(images)
            loss = criterion(output, labels)

            total_loss += loss.item() * labels.size(0)
            correct += output.argmax(1).eq(labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = 100 * correct / total

    return avg_loss, accuracy


def state_dict_on_cpu(model):
    """CPU copy of the weights, so the saved file loads on any machine."""
    return {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}


# =====================================================================================================================
# OPTUNA OBJECTIVE
# =====================================================================================================================
def objective(trial, max_epochs, early_stop_patience):
    if torch.cuda.is_available():
        torch.cuda.empty_cache()  # release memory left over from the previous trial

    hp = suggest_hyperparameters(trial)
    print(f"\n{'=' * 120}\nTrial {trial.number}: {hp}\n{'=' * 120}")

    model, best_val_acc, best_epoch = train_one_config(hp, max_epochs, early_stop_patience, trial=trial)
    trial.set_user_attr("best_epoch", best_epoch)

    # Keep the weights of the best trial so far, so the winning model never has to be retrained
    try:
        best_so_far = trial.study.best_value
    except ValueError:  # no completed trials yet
        best_so_far = float("-inf")
    if best_val_acc > best_so_far:
        torch.save(state_dict_on_cpu(model), BEST_TRIAL_CHECKPOINT)
        print(f"Trial {trial.number} is the best so far ({best_val_acc:.2f}% val acc). Checkpoint saved.")

    return best_val_acc


def parse_args():
    parser = argparse.ArgumentParser(
        description="Hyperparameter search and final model for the BASELINE global ResNet20.")
    parser.add_argument("--trials", type=int, default=DEFAULT_N_TRIALS,
                        help="Configurations to try in this run (added to any trials already in the study).")
    parser.add_argument("--epochs", type=int, default=DEFAULT_MAX_EPOCHS,
                        help="Maximum epochs per trial.")
    parser.add_argument("--patience", type=int, default=DEFAULT_EARLY_STOP_PATIENCE,
                        help="Early-stopping patience: epochs without a validation-accuracy gain.")
    args, _unknown = parser.parse_known_args()  # tolerate extra args from IDEs / notebooks
    return args


if __name__ == '__main__':
    args = parse_args()
    print("CUDA available:", torch.cuda.is_available())
    print("PyTorch CUDA build:", torch.version.cuda)
    print("DEVICE from Config:", DEVICE)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=STUDY_STORAGE,
        load_if_exists=True,  # re-running resumes the same search
        direction="maximize",  # maximise validation accuracy
        sampler=optuna.samplers.TPESampler(seed=SEED),
        # Lenient pruning: a trial is stopped only if it is in the bottom 25% at the same epoch. Different LR
        # schedules learn at different speeds early on, so a median cut-off would be too aggressive.
        pruner=optuna.pruners.PercentilePruner(25.0,
                                               n_startup_trials=PRUNER_STARTUP_TRIALS,
                                               n_warmup_steps=PRUNER_WARMUP_EPOCHS),
    )
    if len(study.trials) == 0:
        study.enqueue_trial(ORIGINAL_CONFIG)  # the original settings are always trial 0
    else:
        # When resuming, offset the sampler seed so it does not re-propose the configurations it tried last run
        study.sampler = optuna.samplers.TPESampler(seed=SEED + len(study.trials))
        print(f"Resuming study '{STUDY_NAME}' with {len(study.trials)} existing trials.")

    study.optimize(lambda trial: objective(trial, args.epochs, args.patience),
                   n_trials=args.trials, gc_after_trial=True)

    # ------------------------------------------------------------------ results
    completed = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
    pruned = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.PRUNED,))
    best_trial = study.best_trial
    best_hp = dict(best_trial.params)

    print(f"\n{'#' * 120}")
    print(f"Search finished: {len(completed)} completed, {len(pruned)} pruned, {len(study.trials)} total trials.")
    print(f"Best trial: #{best_trial.number} | val acc {best_trial.value:.2f}% "
          f"at epoch {best_trial.user_attrs.get('best_epoch')}")
    print("Best hyperparameters:")
    for name, value in best_hp.items():
        print(f"    {name}: {value}")
    try:
        print("Hyperparameter importance (how much each one moved validation accuracy):")
        for name, importance in optuna.importance.get_param_importances(study).items():
            print(f"    {name}: {importance:.3f}")
    except Exception as exc:  # needs enough completed trials; informational only
        print(f"    (not available: {exc})")
    print(f"{'#' * 120}\n")

    # ------------------------------------------------------------------ final model = best trial's weights
    model = ResNet20_DynamicModel(num_classes=NUM_CLASSES).to(DEVICE)
    if BEST_TRIAL_CHECKPOINT.exists():
        model.load_state_dict(torch.load(BEST_TRIAL_CHECKPOINT, map_location=DEVICE))
    else:
        print("Best-trial checkpoint not found; retraining the best configuration.")
        model, _, _ = train_one_config(best_hp, args.epochs, args.patience)

    val_loss, val_acc = validate(model, val_loader)
    print(f"Final model check on validation set: loss {val_loss:.4f}, acc {val_acc:.2f}% "
          f"(search reported {best_trial.value:.2f}%)")

    torch.save(state_dict_on_cpu(model),
               f"re-running_experiments_specialised_models_BASELINE/BASELINE_batch_learning_global_model.pt")
    new_to_original = new_to_original_creation()
    class_to_idx_new = class_to_idx_new
    # Save the mappings used in training, plus the selected hyperparameters
    metadata = {
        'class_to_idx_new': class_to_idx_new,
        'new_to_original': new_to_original,
        'num_subset_classes': NUM_CLASSES,
        'best_hyperparameters': best_hp,
        'best_val_acc': val_acc,
        'best_epoch': best_trial.user_attrs.get("best_epoch"),
        'hpo_study_name': STUDY_NAME,
    }
    with open('re-running_experiments_specialised_models_BASELINE/BASELINE_batch_learning_global_metadata.pkl',
              'wb') as f:
        pickle.dump(metadata, f)
    print("✓ Saved metadata for BASELINE EVALUATION")

    # Every trial's settings and outcome, for your write-up
    trials_summary = [
        {
            "number": t.number,
            "state": t.state.name,
            "best_val_acc": t.value,
            "best_epoch": t.user_attrs.get("best_epoch"),
            "epochs_run": len(t.intermediate_values),
            "params": t.params,
        }
        for t in study.trials
    ]
    with open(OUTPUT_DIR / "BASELINE_hpo_trials.json", "w") as f:
        json.dump(trials_summary, f, indent=2)
    print("✓ Saved per-trial results to BASELINE_hpo_trials.json")