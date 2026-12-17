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

set_seed() # supposedly ensuring seed in split_validation_class_balanced since this method does not have a seed parameter when split_validation_class_balanced is used and instead pulls from the PyTorch Global Number Generator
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
#from ResNet20 import ResNet20
from ResNet20_DynamicModel_Jetson import ResNet20_DynamicModel
from Load_cifar100_Jetson import (outdoors_specialised_models_train_subset)
from Load_cifar100_Jetson import (outdoors_specialised_models_val_subset)
from Load_cifar100_Jetson import (outdoors_specialised_models_test_subset)
from avalanche.benchmarks.scenarios.supervised import class_incremental_benchmark
from avalanche.benchmarks.utils.data import make_avalanche_dataset
from avalanche.benchmarks.utils.data_attribute import DataAttribute
from avalanche.benchmarks.utils.classification_dataset import ClassificationDataset
import numpy as np

from collections.abc import Iterable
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
from avalanche.evaluation.metrics import accuracy_metrics, loss_metrics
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

DEBUG = False
print("\n\n\n################################ HERE BEGINS Train_ResNet20_Outdoors_LwF.py ################################ \n\n\n")

outdoors_specialised_model = ResNet20_DynamicModel(num_classes=0)

avl_train = make_avalanche_dataset(outdoors_specialised_models_train_subset.dataset)
avl_val = make_avalanche_dataset(outdoors_specialised_models_val_subset.dataset)
avl_test = make_avalanche_dataset(outdoors_specialised_models_test_subset.dataset)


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


class_to_idx_new = map_labels_expanding_classifier_benchmark(outdoors_specialised_models_train_subset.dataset)
print("class_to_idx_new:", class_to_idx_new)


def new_to_original_creation(new_to_original=None):
    if new_to_original is None:
        new_to_original = {}

    for original_label, new_idx in class_to_idx_new.items():
        new_to_original[new_idx] = original_label
    return new_to_original

new_to_original = new_to_original_creation()
print("new_to_original:", new_to_original)


if DEBUG:
    print("type(outdoors_specialised_models_train_subset.dataset) AFTER BEING PASSED TO make_avalanche_dataset and re-named avl_train", type(avl_train))
    print("type(outdoors_specialised_models_val_subset.dataset) AFTER BEING PASSED TO make_avalanche_dataset and re-named avl_val", type(avl_val))
    print("type(outdoors_specialised_models_test_subset.dataset) AFTER BEING PASSED TO make_avalanche_dataset and re-named avl_test", type(avl_test))

    print("Print avl_train AFTER BEING PASSED TO make_avalanche_dataset and re-named avl_train:\n", avl_train)
    print("Print avl_val AFTER BEING PASSED TO make_avalanche_dataset and re-named avl_val:\n", avl_val)
    print("Print avl_test AFTER BEING PASSED TO make_avalanche_dataset and re-named avl_test:\n", avl_test)

avl_train = ClassificationDataset(
    [avl_train],
    data_attributes=[DataAttribute(outdoors_specialised_models_train_subset.dataset.coarse_label, "coarse_label"),
                     DataAttribute(outdoors_specialised_models_train_subset.dataset.targets,"targets")],
)
avl_val = ClassificationDataset(
    [avl_val],
    data_attributes=[DataAttribute(outdoors_specialised_models_val_subset.dataset.coarse_label, "coarse_label"),
                     DataAttribute(outdoors_specialised_models_val_subset.dataset.targets, "targets")],
)
avl_test = ClassificationDataset(
    [avl_test],
    data_attributes=[DataAttribute(outdoors_specialised_models_test_subset.dataset.coarse_label, "coarse_label"),
                     DataAttribute(outdoors_specialised_models_test_subset.dataset.targets, "targets")],
)

if DEBUG:
    print("Type avl_train AFTER being passed to ClassificationDataset", type(avl_train))
    print("Type avl_val AFTER being passed to ClassificationDataset", type(avl_val))
    print("Type avl_test AFTER being passed to ClassificationDataset", type(avl_test))

    print("Print avl_train:\n", avl_train)
    print("Print avl_val:\n", avl_val)
    print("Print avl_test:\n", avl_test)

print("Print avl_train.targets.uniques (AS .targets IS A DataAttribute AND THE ONLY WAY TO ACCESS AND PRINT ITS ACTUAL ELEMENTS/VALUES IS USING ATTRIBUTE .uniques):", avl_train.targets.uniques)
print("Print max(avl_train.targets.uniques) in order to be aware of the value that due to the library bug will be assigned to num_classes no matter what my code does (and in this way better mitigate, follow, identify and debug the consequence of such bug):", max(avl_train.targets.uniques))
print("Print len(avl_train.targets.uniques) to know the NUMBER OF FINE CLASSES within the specialised_models_superclasses group of which the specialised subset (e.g. outdoors_specialised_models_train_subset) that is avl_train is composed:", len(avl_train.targets.uniques)) # print number of classes
print("IMPORTANT! Print sorted(avl_train.targets.uniques) AS THIS WILL BE THE OBJECT PASSED TO class_order IN class_incremental_benchmark TO AVOID/AS A WORK-AROUND TO THE num_classes BUG IN THE LIBRARY CODE, since by provideing a class_order, 'class_order = torch.randperm(num_classes).tolist()' within 'if class_order is None:' IS AVOIDED!", sorted(avl_train.targets.uniques))# print class_order

outdoors_specialised_models_benchmark = class_incremental_benchmark({"train": avl_train, "test": avl_test, "valid": avl_val},
                                                                    class_order=sorted(avl_train.targets.uniques), num_classes_per_exp=[2, 2, 2, 2, 69]) # which is equivalent to num_experiences=5 due to the reasons explained in previous version)


if DEBUG:
    print("sorted(avl_train.targets.uniques)",sorted(avl_train.targets.uniques))
    for i, exp in enumerate(outdoors_specialised_models_benchmark.train_stream):
        print("print(i, exp.classes_in_this_experience -- outdoors_specialised_models_benchmark)", i, exp.classes_in_this_experience)

    print("Print outdoors_specialised_models_benchmark:", outdoors_specialised_models_benchmark)
    print('Print outdoors_specialised_models_benchmark.streams["train"]',outdoors_specialised_models_benchmark.streams["train"])
    print('Print outdoors_specialised_models_benchmark.streams["test"]', outdoors_specialised_models_benchmark.streams["test"])
    print('Print outdoors_specialised_models_benchmark.streams["valid"]', outdoors_specialised_models_benchmark.streams["valid"])

# IMPORTANT!!!!! This time, we do want to keep these as streams and NOT to further divide each stream into its composing experiences. This time,
# since class_incremental_benchmark is actually being used to create a CLScenario for use in training in a class-IL manner, and NOT as functionality
# for splitting the dataset into specialised model subsets (as we did previously in Load_Cifar100_v7.py, when class_incremental_benchmark was used
# last), we want to keep the stream objects intact without breaking them apart into its composing experience objects, as the experience objects are
# to be managed by the Avalanche training functionality/training loop to ensure the specialised model is trained in a class_IL manner with each
# experience being used for a subsequent incremental training round.
outdoors_specialised_models_train_stream_class_il = outdoors_specialised_models_benchmark.streams["train"]
outdoors_specialised_models_val_stream_class_il = outdoors_specialised_models_benchmark.streams["valid"]
outdoors_specialised_models_test_stream_class_il = outdoors_specialised_models_benchmark.streams["test"]

if DEBUG:
    for i, exp in enumerate(outdoors_specialised_models_train_stream_class_il):
        print("print(i, exp.classes_in_this_experience -- outdoors_specialised_models_train_stream_class_il)", i, exp.classes_in_this_experience)

    for i, exp in enumerate(outdoors_specialised_models_val_stream_class_il):
        print("print(i, exp.classes_in_this_experience -- outdoors_specialised_models_val_stream_class_il)", i, exp.classes_in_this_experience)

    for i, exp in enumerate(outdoors_specialised_models_test_stream_class_il):
        print("print(i, exp.classes_in_this_experience -- outdoors_specialised_models_test_stream_class_il)", i,
              exp.classes_in_this_experience)

    print("type(outdoors_specialised_models_train_stream_class_il -- OBJECT THROUGH WHICH TRAINING LOOP IS CURRENTLY ITERATING)", type(outdoors_specialised_models_train_stream_class_il))
    print("type(outdoors_specialised_models_train_stream_class_il.exps_iter -- OBJECT THROUGH WHICH TRAINING LOOP HAS BEEN SET TO ITERATE THROUGH IN THE PAST FOR TESTING EFFECTS)", type(outdoors_specialised_models_train_stream_class_il.exps_iter))
    print('type(outdoors_specialised_models_benchmark.train_stream -- OBJECT THROUGH WHICH TRAINING LOOP HAS BEEN SET TO ITERATE THROUGH IN THE PAST FOR TESTING EFFECTS', type(outdoors_specialised_models_benchmark.train_stream), 'ALSOOOOOO, benchmark.train_stream KNOWN TO BE EQUAL TO benchmark.streams["train"]); CHECK TO VERIFY')
    print("type(outdoors_specialised_models_train_stream_class_il.exps_iter[0])", type(outdoors_specialised_models_train_stream_class_il.exps_iter[0]))



class LwFTrainer(SupervisedTemplate):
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
        #self.class_to_idx = {}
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
        self.lr_decay_factor = lr_decay_factor # 'Multiply lr by this much every step of decay'
        self.lr_decay_every = lr_decay_every # 'Step decay every this many epochs'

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

        if MATCH_AUTHOR_DISTILL: # Match authors' implementation --> F.kl_div(...) * number_of_outputs

            print(f"  scale used in dist_loss: {scale}")
            kl_divergence = F.kl_div(student_log_probs,teacher_probs,reduction="batchmean") * scale

        if MATCH_AUTHOR_DISTILL == False:

            kl_divergence = F.kl_div(student_log_probs,teacher_probs,reduction="batchmean") * (T ** 2)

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

        self.model.train()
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
        losses = []

        if eval_streams is None:
            eval_streams = [experience]
        for i, exp in enumerate(eval_streams):
            if not isinstance(exp, Iterable):
                eval_streams[i] = [exp]
        for _ in range(self.train_epochs):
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
                        print(f"  Distillation loss (teacher {self.teacher_classes}): {dist_loss.item():.6f}")

                    # Alpha adjustment chosen by the DIFFERENCE_CE_DIST switches (set for every run by the search).
                    # Previously always on, with mode="difference_ce_dist_020", threshold=0.1, verbose=True:
                    # self.difference_ce_dist(ce_loss, dist_loss, experience, mode="difference_ce_dist_020", threshold=0.1, verbose=True)
                    if DIFFERENCE_CE_DIST:
                        self.difference_ce_dist(ce_loss, dist_loss, experience, mode=DIFFERENCE_CE_DIST_MODE,
                                                threshold=DIFFERENCE_CE_DIST_THRESHOLD, verbose=VERBOSE)

                    if MATCH_AUTHOR_LOSS:
                        loss = ce_loss + (self.alpha * dist_loss)
                        if VERBOSE:
                            print(f"  Total loss AFTER HAVING INCREASED ALPHA, loss that is to be backpropagated: {loss.item():.6f}")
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
                if VERBOSE:  # printed every batch before; now only with VERBOSE, as in the Nature script
                    print(f"  Backpropagated loss: {loss.item():.6f}\n Backpropagation is occurring!")

                # Freezing strategy chosen by the FREEZING_* switches (set for every run by the search). Previously
                # hard-coded to FREEZING_ORIGINAL:
                # self.apply_freezing(_, experience.current_experience, ft_shared_after=self.ft_shared_after, ft_shared_after_classifier=self.ft_shared_after, condition="standard", freeze_onwards=0, independent_old_rows=False)
                self.apply_selected_freezing(_, experience.current_experience)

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
            losses.append(epoch_loss)
            losses.sort(reverse=False)
            print(f"losses: {losses}")
            epoch_acc = avg_acc
            accuracies.append(epoch_acc)
            accuracies.sort(reverse=True)
            print(f"accuracies: {accuracies}")
            self._after_training_epoch(**kwargs)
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
            f"Old classes = {sorted(self.old_classes)}"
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

    def expand_classifier(self, model: nn.Module, experience: CLExperience):
        """Expand the classifier AND expand all previous teachers."""

        experience_classes = set(experience.dataset.targets.uniques)
        num_new_classes = len(experience_classes - self.old_classes)

        if num_new_classes <= 0:
            print(f"No new classes. Classifier remains at {model.num_classes}")
            return False

        old_num_classes = model.num_classes
        new_num_classes = old_num_classes + num_new_classes

        print(f"Expanding classifier from {old_num_classes} to {new_num_classes} classes")

        # Expand STUDENT classifier
        device = model.linear.weight.device
        dtype = model.linear.weight.dtype

        new_classifier = nn.Linear(
            in_features=int(model.in_features),
            out_features=int(new_num_classes),
            bias=True
        ).to(device=device, dtype=dtype)

        with torch.no_grad():
            new_classifier.weight[:old_num_classes].copy_(model.linear.weight)
            new_classifier.bias[:old_num_classes].copy_(model.linear.bias)
            init.kaiming_normal_(new_classifier.weight[old_num_classes:])
            nn.init.constant_(new_classifier.bias[old_num_classes:], 0.0)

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

            print(f"Expanding teacher {experience.current_experience} from {old_teacher_size} to {new_num_classes} classes")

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
            self.loss = self.criterion(self.mb_output, targets)


            self._after_eval_iteration(**kwargs)


    def evaluate_all_experiences(self, experience: CLExperience, eval_streams: Optional[
        Sequence[Union[TExperienceType, Iterable[TExperienceType]]]] = None):
        """Evaluate on all experiences seen so far."""
        print(f"\n{'=' * 60}")
        print(f"EVALUATING ALL EXPERIENCES UP TO {experience.current_experience}")
        print(f"{'=' * 60}\n")

        current_exp_id = experience.current_experience

        if current_exp_id not in self.experience_accuracies:
            self.experience_accuracies[current_exp_id] = {}
            self.experience_losses[current_exp_id] = {}

        if eval_streams is None:
            eval_streams = [experience]

        self.model.eval()

        for stream_idx, eval_stream in enumerate(eval_streams):
            if not isinstance(eval_stream, Iterable):
                eval_stream = [eval_stream]

            for exp in eval_stream:
                exp_id = exp.current_experience

                # Don't evaluate future experiences
                if exp_id > current_exp_id:
                    break

                # Prepare eval data
                eval_adapted_dataset = exp.dataset.eval()
                eval_dataloader = self.make_eval_dataloader_for_evaluate_all_experiences_and_bwt(eval_adapted_dataset, self.eval_mb_size)

                total_loss = 0.0
                total_correct = 0
                total_samples = 0

                with torch.no_grad():
                    for self.mbatch in eval_dataloader:
                        self.unpack_minibatch()
                        targets = self.map_targets()

                        student_logits = self.model(self.mb_x)
                        loss = self.criterion(student_logits, targets)


                        total_loss += loss.item() * targets.size(0)
                        predictions = torch.argmax(student_logits, dim=1)

                        predictions = self.map_targets_back_to_original(predictions)
                        targets = self.map_targets_back_to_original(targets)

                        total_correct += (predictions == targets).sum().item()
                        total_samples += targets.size(0)

                avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
                accuracy = (total_correct / total_samples * 100) if total_samples > 0 else 0.0

                # Store results
                self.experience_accuracies[current_exp_id][exp_id] = accuracy
                self.experience_losses[current_exp_id][exp_id] = avg_loss

                print(
                    f"AFTER TRAINING ON Exp {current_exp_id}, "
                    f"performance on Exp {exp_id}: Loss = {avg_loss:.6f} | Accuracy = {accuracy:.2f}%"
                )

        # Compute backward transfer AFTER all evaluations
        self._compute_backward_transfer_internal()

    def _compute_backward_transfer_internal(self):
        """Compute and print backward transfer after evaluation."""
        print(f"\n{'=' * 80}")
        print(f"BACKWARD TRANSFER ANALYSIS")
        print(f"{'=' * 80}\n")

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

        current_exp_id = experience.current_experience

        if current_exp_id not in self.experience_accuracies:
            self.experience_accuracies[current_exp_id] = {}
            self.experience_losses[current_exp_id] = {}

        if eval_streams is None:
            eval_streams = [experience]

        self.model.eval()

        for stream_idx, eval_stream in enumerate(eval_streams):
            if not isinstance(eval_stream, Iterable):
                eval_stream = [eval_stream]

            for exp in eval_stream:
                exp_id = exp.current_experience

                # Don't evaluate future experiences
                if exp_id > current_exp_id:
                    break

                # Prepare eval data
                eval_adapted_dataset = exp.dataset.eval()
                eval_dataloader = self.make_eval_dataloader_for_evaluate_all_experiences_and_bwt(eval_adapted_dataset, self.eval_mb_size)

                total_loss = 0.0
                total_correct = 0
                total_samples = 0

                with torch.no_grad():
                    for self.mbatch in eval_dataloader:
                        self.unpack_minibatch()
                        targets = self.map_targets()

                        student_logits = self.model(self.mb_x)
                        loss = self.criterion(student_logits, targets)


                        total_loss += loss.item() * targets.size(0)
                        predictions = torch.argmax(student_logits, dim=1)


                        total_correct += (predictions == targets).sum().item()
                        total_samples += targets.size(0)

                avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
                accuracy = (total_correct / total_samples * 100) if total_samples > 0 else 0.0

                print(
                    f"Experience {current_exp_id}, "
                    f"Epoch {epoch}: Loss = {avg_loss:.6f} | Accuracy = {accuracy:.2f}%"
                    f"\n{'...' * 60}\n"
                )

    def make_eval_dataloader_for_evaluate_all_experiences_and_bwt(self,
            eval_adapted_dataset: Optional[Dataset],
            batch_size: int,
            num_workers=0,
            shuffle=True,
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

    def difference_ce_dist(self, ce_loss, dist_loss, experience, mode="difference_ce_dist", threshold=0.1, verbose=True):
        ce, dist = ce_loss.item(), dist_loss.item()
        diff = ce - dist
        if diff <= threshold:
            return

        if mode == "difference_ce_dist_020":
            increase = diff / 2
            self.alpha = self.original_alpha + increase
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

    def apply_selected_freezing(self, epoch, current_experience: int):
        """Apply the freezing strategy whose FREEZING_* switch is on, with the apply_freezing arguments listed in
        apply_freezing's comments. The two FROM_EXPERIENCE_2_ONWARDS strategies use freeze_onwards=2, as in the comments
        (fixed, as in OPTIMISING_Train_ResNet20_Nature_LwF.py). No switch on = no freezing (plain LwF)."""
        if FREEZING_ORIGINAL:
            self.apply_freezing(epoch, current_experience, ft_shared_after=self.ft_shared_after,
                                ft_shared_after_classifier=self.ft_shared_after, condition="standard",
                                freeze_onwards=0, independent_old_rows=False)
        if FREEZING_ORIGINAL_BUT_INDEPENDENT_CONDITION_FOR_SHARED_LAYERS_AND_OLD_ROWS:
            self.apply_freezing(epoch, current_experience, ft_shared_after=self.ft_shared_after,
                                ft_shared_after_classifier=epoch, condition="standard",
                                freeze_onwards=0, independent_old_rows=True)
        if FREEZING_ORIGINAL_BUT_FROM_EXPERIENCE_2_ONWARDS:
            self.apply_freezing(epoch, current_experience, ft_shared_after=self.ft_shared_after,
                                ft_shared_after_classifier=self.ft_shared_after, condition="standard",
                                freeze_onwards=2, independent_old_rows=False)
        if FREEZING_ORIGINAL_BUT_FROM_EXPERIENCE_2_ONWARDS_AND_INDEPENDENT_CONDITION_FOR_SHARED_LAYERS_AND_OLD_ROWS:
            self.apply_freezing(epoch, current_experience, ft_shared_after=self.ft_shared_after,
                                ft_shared_after_classifier=epoch, condition="standard",
                                freeze_onwards=2, independent_old_rows=True)
        if FREEZING_SHARED_LAYERS_AFTER_EPOCH_SURPASSES_ft_shared_after_AND_INDEPENDENT_OLD_ROWS:
            self.apply_freezing(epoch, current_experience, ft_shared_after=self.ft_shared_after,
                                ft_shared_after_classifier=epoch, condition="surpasses",
                                freeze_onwards=0, independent_old_rows=True)
        if FREEZING_SHARED_LAYERS_AND_OLD_ROWS_AFTER_EPOCH_SURPASSES_ft_shared_after:
            self.apply_freezing(epoch, current_experience, ft_shared_after=self.ft_shared_after,
                                ft_shared_after_classifier=self.ft_shared_after, condition="surpasses",
                                freeze_onwards=0, independent_old_rows=False)
        return self.model


# =====================================================================================================================
# HYPERPARAMETER SEARCH
#
# How the search works (same approach as OPTIMISING_Train_ResNet20_Nature_LwF.py):
#   1. Optuna (TPE sampler) proposes a configuration: the training settings (lr, momentum, weight decay, batch size,
#      train_epochs, temperature, alpha) and the LwF switches (freezing strategy, ft_shared_after, and
#      DIFFERENCE_CE_DIST with its mode and threshold). As in the original loop, lr and weight decay can differ per
#      experience (lr_exp0, weight_decay_exp1, ...). This trainer has no early stopping, so acc_limit, acc_threshold,
#      loss_threshold and patience (searched in the Nature script) would have no effect and are not searched.
#   2. A fresh model (same seed every run) is trained on experiences 0, 1 and 2, like the original loop.
#   3. After each experience the model is scored on the VALIDATION experiences seen so far. Clearly unpromising runs
#      are stopped early (pruned) after experience 1: those in the bottom 25% of the finished runs' balance (see 4.)
#      after experience 1.
#   4. The best run is the one with the best STABILITY-PLASTICITY BALANCE, not the highest ACC:
#        balance = harmonic mean of the validation accuracies on experiences 0, 1 and 2 after training experience 2.
#      Experiences 0 and 1 show what the model kept (stability), experience 2 what it has just learned (plasticity).
#      A harmonic mean is pulled down by its lowest value, so a run only scores well if it does well on all three:
#      forgetting an old experience or failing to learn the new one both lower it. A run only counts as a potential
#      best run if its final validation ACC (average over experiences 0-2) is at least ACC_FLOOR (42.0%). Runs
#      below the floor always rank below the runs that reach it (see selection_score).
#      The best run's three models and metadata are kept in final_specialised_models/hpo_outdoors_lwf_balance_ratios/best_run
#      (nothing is copied to final_specialised_models/). The test stream is never used, so the test results you
#      report later stay unbiased.
# Per-experience settings keep the ratios between experiences of the original configuration: only the first value of
# each is searched and the others are derived from it (see FIXED_RATIO_GROUPS above suggest_config).
# Run 0 always uses the previous settings (FREEZING_ORIGINAL, difference_ce_dist_020 with threshold 0.1,
# lr 0.001 / 0.001 / 0.0001 and weight decay 0.05 / 0.0005 / 0.0005 for experiences 0 / 1 / 2, batch 32, 50 epochs,
# ...), so they are always among the candidates.
#
# Progress is stored in final_specialised_models/hpo_outdoors_lwf_balance_ratios/outdoors_lwf_balance_ratios_hpo.db.
# Re-running the script resumes the search and adds more runs.
# Delete the hpo_outdoors_lwf_balance_ratios folder to start this search again from scratch.
# When this search starts from scratch, finished runs of the earlier searches (hpo_outdoors_lwf_balance and
# hpo_outdoors_lwf) are carried over and re-scored if their per-experience settings follow the original ratios. In
# practice that is only the original configuration: the earlier searches chose each experience's values independently.
#
# Command-line options (all optional):  --trials 150
# =====================================================================================================================
import argparse
import csv
import json
import shutil
import time
from statistics import harmonic_mean, mean

OUTPUT_DIR = Path("re-running_experiments_specialised_models")
HPO_DIR = OUTPUT_DIR / "hpo_outdoors_lwf_balance_ratios"
STUDY_NAME = "outdoors_lwf_balance_ratios_hpo"
STUDY_STORAGE = f"sqlite:///{(HPO_DIR / 'outdoors_lwf_balance_ratios_hpo.db').as_posix()}"
# Earlier searches (database, study name). When this search starts from scratch, their finished runs whose
# per-experience settings follow ORIGINAL_CONFIG's ratios are carried over.
PREVIOUS_STUDIES = [
    (OUTPUT_DIR / "hpo_outdoors_lwf_balance" / "outdoors_lwf_balance_hpo.db", "outdoors_lwf_balance_hpo"),
    (OUTPUT_DIR / "hpo_outdoors_lwf" / "outdoors_lwf_hpo.db", "outdoors_lwf_hpo"),
]
ACC_FLOOR = 42.0  # (%) final validation ACC a run must reach to count as a potential best run
BEST_DIR = HPO_DIR / "best_run"  # models of the best run so far
NUM_TRAINED_EXPERIENCES = 3  # the original loop trains experiences 0, 1 and 2, and stops at experience 3

DEFAULT_N_TRIALS = 150  # runs per session (added to any already in the study)
PRUNER_BOTTOM_PERCENT = 25.0  # a run is pruned if it is in the bottom 25% of finished runs after the same experience
PRUNER_STARTUP_TRIALS = 5  # runs that always finish before pruning starts
PRUNER_WARMUP_STEPS = 1  # a run can be pruned after experience 1 at the earliest (experience 0 says little)
LR_DECAY_FACTOR = 0.1  # not tuned: this trainer's train_experience has no learning-rate decay (step_lr is never called)
EVAL_MB_SIZE = 32  # evaluation only, same as before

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
# freeze_onwards is not searched: apply_selected_freezing uses freeze_onwards=2 (as in the Nature script)
DIFFERENCE_CE_DIST_MODES = ["difference_ce_dist_020", "difference_ce_dist_0"]  # the two modes of difference_ce_dist()

# Values set when the setting that reads them is switched off (they have no effect then): your previous values
DEFAULTS_WHEN_UNUSED = {
    "difference_ce_dist_mode": "difference_ce_dist_020",  # used only when difference_ce_dist is on
    "difference_ce_dist_threshold": 0.1,
    "ft_shared_after": 50,  # used only when something is frozen
}

# The configuration this script used before the search was added. It runs first.
ORIGINAL_CONFIG = {
    "freezing_strategy": "FREEZING_ORIGINAL",
    "difference_ce_dist": True,
    "difference_ce_dist_mode": "difference_ce_dist_020",
    "difference_ce_dist_threshold": 0.1,
    "lr_exp0": 0.001,
    "lr_exp1": 0.001,
    "lr_exp2": 0.0001,
    "momentum": 0.9,
    "weight_decay_exp0": 5e-2,
    "weight_decay_exp1": 5e-4,
    "weight_decay_exp2": 5e-4,
    "train_mb_size": 32,
    "train_epochs": 50,
    "temperature": 2.0,
    "alpha": 1.0,
    "ft_shared_after": 50,
}

MODEL_FILES = [  # (model file, metadata file) after experiences 0, 1, 2: same names as the original script
    ("Experience_0_outdoors_model.pt", "Experience_0_outdoors_metadata.pkl"),
    ("Experience_1_outdoors_model.pt", "Experience_1_outdoors_metadata.pkl"),
    ("final_outdoors_model.pt", "final_outdoors_metadata.pkl"),
]


# =====================================================================================================================
# SEARCH SPACE
# =====================================================================================================================
# Per-experience settings keep the ratios between experiences of ORIGINAL_CONFIG. Only the first setting of each group is
# searched; the others are derived from it, e.g. lr_exp1 = lr_exp0 * ORIGINAL lr_exp1 / ORIGINAL lr_exp0. Whole-number
# settings (epochs, ft_shared_after) are rounded to the nearest whole number.
FIXED_RATIO_GROUPS = [
    ("lr_exp0", "lr_exp1", "lr_exp2"),  # 0.001, 0.001, 0.0001
    ("weight_decay_exp0", "weight_decay_exp1", "weight_decay_exp2"),  # 0.05, 0.0005, 0.0005
]
DERIVED_SETTINGS = [setting for group in FIXED_RATIO_GROUPS for setting in group[1:]]


def derive_fixed_ratio_settings(config):
    """Set every derived setting from the first setting of its group, with ORIGINAL_CONFIG's ratios. For the original
    values, scale is exactly 1, so the original configuration is reproduced exactly."""
    for base, *derived in FIXED_RATIO_GROUPS:
        scale = config[base] / ORIGINAL_CONFIG[base]
        for setting in derived:
            value = ORIGINAL_CONFIG[setting] * scale
            if isinstance(ORIGINAL_CONFIG[setting], int):
                value = max(1 if setting.startswith("train_epochs") else 0, int(value + 0.5))
            config[setting] = value
    return config


def follows_fixed_ratios(config):
    """True if a configuration (e.g. from an earlier search) already has ORIGINAL_CONFIG's ratios."""
    expected = derive_fixed_ratio_settings(dict(config))
    return all(abs(config[s] - expected[s]) <= 1e-9 * max(abs(expected[s]), 1e-12) for s in DERIVED_SETTINGS)


def is_original_config(config):
    return config is not None and all(config.get(k) == v for k, v in ORIGINAL_CONFIG.items())


def suggest_config(trial):
    """Ranges include the previous values (see ORIGINAL_CONFIG)."""
    config = {
        "freezing_strategy": trial.suggest_categorical("freezing_strategy", FREEZING_STRATEGIES),
        "difference_ce_dist": trial.suggest_categorical("difference_ce_dist", [True, False]),
        # Per experience, as in the original loop (which changed lr and weight decay between experiences). Only the
        # experience-0 values are searched; experiences 1 and 2 keep ORIGINAL_CONFIG's ratios (FIXED_RATIO_GROUPS):
        # lr_exp1 = lr_exp0 and lr_exp2 = lr_exp0 / 10; weight_decay_exp1 = weight_decay_exp2 = weight_decay_exp0 / 100.
        # The ranges keep every derived value between 1e-5 and 1e-1.
        "lr_exp0": trial.suggest_float("lr_exp0", 1e-4, 1e-1, log=True),
        "momentum": trial.suggest_float("momentum", 0.8, 0.99),
        "weight_decay_exp0": trial.suggest_float("weight_decay_exp0", 1e-3, 1e-1, log=True),
        "train_mb_size": trial.suggest_categorical("train_mb_size", [32, 64, 128, 256]),
        "train_epochs": trial.suggest_int("train_epochs", 10, 80),
        "temperature": trial.suggest_float("temperature", 1.0, 4.0),
        "alpha": trial.suggest_float("alpha", 0.25, 4.0, log=True),
    }
    # Only sampled when the setting that reads them is on (otherwise they have no effect)
    if config["difference_ce_dist"]:
        config["difference_ce_dist_mode"] = trial.suggest_categorical("difference_ce_dist_mode", DIFFERENCE_CE_DIST_MODES)
        config["difference_ce_dist_threshold"] = trial.suggest_float("difference_ce_dist_threshold", 0.0, 0.5)
    if config["freezing_strategy"] != NO_FREEZING:
        config["ft_shared_after"] = trial.suggest_int("ft_shared_after", 0, 80)
    for name, value in DEFAULTS_WHEN_UNUSED.items():
        config.setdefault(name, value)
    return derive_fixed_ratio_settings(config)


def apply_switches(config):
    """Set the module-level switches that LwFTrainer reads: the freezing flags (read by apply_selected_freezing) and
    DIFFERENCE_CE_DIST with its mode and threshold. Exactly one freezing flag is switched on (none for NO_FREEZING)."""
    module_globals = globals()
    for flag in FREEZING_FLAGS:
        module_globals[flag] = (flag == config["freezing_strategy"])
    module_globals["DIFFERENCE_CE_DIST"] = config["difference_ce_dist"]
    module_globals["DIFFERENCE_CE_DIST_MODE"] = config["difference_ce_dist_mode"]
    module_globals["DIFFERENCE_CE_DIST_THRESHOLD"] = config["difference_ce_dist_threshold"]


def apply_experience_settings(lwf_trainer, config, i):
    """Settings that change per experience, as the original loop did before training each experience: lr and weight
    decay (both take effect when expand_classifier rebuilds the optimizer). The values of
    experiences 1 and 2 keep ORIGINAL_CONFIG's ratios to the first one (set in suggest_config, see
    FIXED_RATIO_GROUPS)."""
    lwf_trainer.lr = config[f"lr_exp{i}"]
    lwf_trainer.weight_decay = config[f"weight_decay_exp{i}"]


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
        loader = DataLoader(outdoors_specialised_models_val_stream_class_il[j].dataset.eval(),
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
        # Stability-plasticity balance: harmonic mean of the final accuracies on all experiences (see the header)
        "balance": harmonic_mean(final_row),
        "aia": mean(mean(row) for row in acc_matrix),
        # Same definition as _compute_backward_transfer_internal (the last experience counts with BWT 0)
        "bwt": mean(final_row[j] - acc_matrix[j][j] for j in range(last + 1)),
        "acc_matrix": acc_matrix,
    }


def selection_score(scores):
    """What the search maximises. A run whose final validation ACC reaches ACC_FLOOR scores its balance (0-100).
    A run below the floor scores ACC - ACC_FLOOR (negative), so it always ranks below every run that reaches the
    floor; among runs below the floor, the one closest to it ranks best, which steers the search towards the floor."""
    if scores["final_acc"] >= ACC_FLOOR:
        return scores["balance"]
    return scores["final_acc"] - ACC_FLOOR


def result_attrs(scores):
    """The results stored with every finished run (and shown in all_runs.csv)."""
    return {"selection_score": selection_score(scores), "balance": scores["balance"],
            "acc_floor_met": scores["final_acc"] >= ACC_FLOOR,
            **{k: scores[k] for k in ("final_acc", "aia", "bwt", "acc_matrix")}}


def run_lwf_trainer(config, trial=None):
    """Train a fresh model on experiences 0, 1, 2 with one configuration.

    Returns (scores, checkpoints): scores from summarise_accuracies, and for each experience the
    (state_dict, metadata) pair in the same form the original script saved. If an Optuna trial is passed, the
    balance so far
    (harmonic mean of the validation accuracies) after each experience is reported so the pruner can stop unpromising runs.
    """
    apply_switches(config)

    # Same seed for every run: same starting weights and data order, so runs differ only in their settings
    set_seed()
    RNGManager.set_random_seeds(SEED)
    model = ResNet20_DynamicModel(num_classes=0)

    lwf_trainer = LwFTrainer(model=model, device=DEVICE,
                             lr=config["lr_exp0"], momentum=config["momentum"],
                             weight_decay=config["weight_decay_exp0"], lr_decay_factor=LR_DECAY_FACTOR,
                             temperature=config["temperature"], alpha=config["alpha"],
                             train_mb_size=config["train_mb_size"], train_epochs=config["train_epochs"],
                             eval_mb_size=EVAL_MB_SIZE,
                             ft_shared_after=config["ft_shared_after"],  # patience not passed, as before (no early stopping)
                             # Same evaluator as before (no metrics), without the progress-bar logger (output only)
                             evaluator=EvaluationPlugin(loggers=[], collect_all=True),
                             eval_every=1, )

    seen_experiences = []
    seen_experiences_val = []
    acc_matrix = []
    checkpoints = []
    try:
        for experience in outdoors_specialised_models_train_stream_class_il:
            i = experience.current_experience
            if i >= NUM_TRAINED_EXPERIENCES:
                break
            apply_experience_settings(lwf_trainer, config, i)
            print(f"[HPO] Experience {i}: classes {experience.classes_in_this_experience} | lr {lwf_trainer.lr} | "
                  f"weight_decay {lwf_trainer.weight_decay}")
            seen_experiences.append(experience)
            seen_experiences_val.append(outdoors_specialised_models_val_stream_class_il[i])
            lwf_trainer.train(experience, [seen_experiences, seen_experiences_val])

            acc_matrix.append(validation_accuracies(lwf_trainer.model, i))
            checkpoints.append((state_dict_on_cpu(lwf_trainer.model), {
                'class_to_idx_new': class_to_idx_new,
                'new_to_original': new_to_original_creation(),
                'num_subset_classes': len(lwf_trainer.old_classes),
                'feature_dim': lwf_trainer.model.linear.weight.shape[1],
                'subset_name': 'outdoors_specialised_models_train_subset'
            }))
            balance_so_far = harmonic_mean(acc_matrix[-1])  # stability-plasticity balance over the experiences seen
            print(f"[HPO] After experience {i}: validation accuracy per experience "
                  f"{[round(a, 2) for a in acc_matrix[-1]]}, average {mean(acc_matrix[-1]):.2f}%, "
                  f"balance {balance_so_far:.2f}")

            if trial is not None:
                trial.set_user_attr("acc_matrix", acc_matrix)  # kept for pruned runs too
                trial.report(balance_so_far, step=i)
                if trial.should_prune():
                    print(f"[HPO] Run {trial.number} pruned after experience {i}.")
                    raise optuna.TrialPruned()
    finally:
        del lwf_trainer, model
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
    info = {"trial": trial_number, "config": config, **result_attrs(scores)}
    with open(BEST_DIR / "info.json", "w") as f:  # written last: marks the folder as complete
        json.dump(info, f, indent=2)


def objective(trial):
    config = suggest_config(trial)
    trial.set_user_attr("config", config)
    print(f"\n{'#' * 120}\n[HPO] Run {trial.number}: {config}\n{'#' * 120}")
    start = time.time()

    scores, checkpoints = run_lwf_trainer(config, trial=trial)

    minutes = (time.time() - start) / 60
    score = selection_score(scores)
    trial.set_user_attr("minutes", round(minutes, 2))
    for attr, value in result_attrs(scores).items():
        trial.set_user_attr(attr, value)

    # Keep the best run's models so the winner never has to be retrained
    try:
        best_so_far = trial.study.best_value
    except ValueError:  # no finished runs yet
        best_so_far = float("-inf")
    if score > best_so_far:
        save_best_checkpoints(checkpoints, trial.number, config, scores)
        print(f"[HPO] Run {trial.number} is the best so far. Models saved to {BEST_DIR}")
    floor_note = "reaches" if scores["final_acc"] >= ACC_FLOOR else "is below"
    print(f"[HPO] Run {trial.number} finished in {minutes:.1f} min: balance {scores['balance']:.2f} | "
          f"final ACC {scores['final_acc']:.2f}% ({floor_note} the {ACC_FLOOR}% floor) | AIA {scores['aia']:.2f}% | "
          f"BWT {scores['bwt']:+.2f}% | selection score {score:.2f}")
    return score


def import_previous_runs(study):
    """Carry over the finished runs of the earlier searches whose per-experience settings follow ORIGINAL_CONFIG's
    ratios, re-scored with selection_score. Training has not changed, so their validation accuracies still hold and they
    need not be trained again. The earlier searches chose each experience's values independently, so in practice this
    is only the original configuration. Pruned runs are not carried over (their accuracies were not stored)."""
    imported = 0
    carried = set()
    for db, previous_name in PREVIOUS_STUDIES:
        if not db.exists():
            continue
        try:
            previous = optuna.load_study(study_name=previous_name, storage=f"sqlite:///{db.as_posix()}")
        except KeyError:
            print(f"[HPO] {db} has no study called '{previous_name}'; nothing carried over from it.")
            continue
        for t in previous.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,)):
            config = t.user_attrs.get("config")
            acc_matrix = t.user_attrs.get("acc_matrix")
            if not config or not acc_matrix or len(acc_matrix) != NUM_TRAINED_EXPERIENCES:
                continue
            key = json.dumps(config, sort_keys=True)
            if key in carried or not follows_fixed_ratios(config):
                continue  # already carried over from another search (the same run), or other ratios
            carried.add(key)
            scores = summarise_accuracies(acc_matrix)
            searched = {k: v for k, v in t.params.items() if k not in DERIVED_SETTINGS}
            study.add_trial(optuna.trial.create_trial(
                params=searched, distributions={k: t.distributions[k] for k in searched},
                value=selection_score(scores),
                intermediate_values={i: harmonic_mean(row) for i, row in enumerate(acc_matrix)},
                user_attrs={"config": config, "minutes": t.user_attrs.get("minutes", ""),
                            "previous_run": f"{previous_name} run #{t.number}", **result_attrs(scores)}))
            imported += 1
    print(f"[HPO] Carried over {imported} finished runs from the earlier searches whose per-experience settings follow "
          f"the original ratios, re-scored with the stability-plasticity balance and the {ACC_FLOOR}% ACC floor.")
    return imported


def mark_interrupted_runs_failed(study):
    """Runs still marked RUNNING come from an interrupted session; mark them failed so the results stay clean."""
    for trial in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
        study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
        print(f"[HPO] Run {trial.number} was interrupted last time; marked as failed.")


def export_all_runs(study):
    """Every run's settings and scores, for your write-up."""
    fields = list(ORIGINAL_CONFIG) + [k for k in DEFAULTS_WHEN_UNUSED if k not in ORIGINAL_CONFIG]
    with open(HPO_DIR / "all_runs.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "previous_run", "state", "selection_score", "balance", "final_acc", "acc_floor_met",
                         "aia", "bwt", "val_acc_exp0", "val_acc_exp1", "val_acc_exp2", "experiences_run", "minutes"]
                        + fields)
        for t in study.trials:
            config = t.user_attrs.get("config") or {**t.params}
            final_row = list((t.user_attrs.get("acc_matrix") or [[]])[-1]) + [""] * 3
            writer.writerow([t.number, t.user_attrs.get("previous_run", ""), t.state.name,
                             "" if t.value is None else t.value, t.user_attrs.get("balance", ""),
                             t.user_attrs.get("final_acc", ""), t.user_attrs.get("acc_floor_met", ""),
                             t.user_attrs.get("aia", ""), t.user_attrs.get("bwt", "")] + final_row[:3] +
                            [len(t.intermediate_values), t.user_attrs.get("minutes", "")] +
                            [config.get(k, "") for k in fields])
    with open(HPO_DIR / "all_runs.json", "w") as f:
        json.dump([{"number": t.number, "state": t.state.name, "selection_score": t.value, "params": t.params,
                    "experiences_run": len(t.intermediate_values), **t.user_attrs} for t in study.trials], f, indent=2)
    print(f"✓ Saved every run's settings and scores to {HPO_DIR / 'all_runs.csv'} (and .json)")


def publish_best(study):
    """Make sure best_run holds the best run's models and metadata, and save its settings to best_config.json.
    Nothing is copied to final_specialised_models/: the models there are left untouched."""
    best_trial = study.best_trial
    info_path = BEST_DIR / "info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    if info.get("trial") != best_trial.number:
        # The best run was carried over from the previous search (its models were never saved here), or a session was
        # interrupted right after saving. Same seed and same training, so retraining gives the same model.
        print(f"[HPO] The saved models are not from the best run (#{best_trial.number}); retraining it to recreate them.")
        scores, checkpoints = run_lwf_trainer(best_trial.user_attrs["config"])
        recorded = [round(a, 4) for a in best_trial.user_attrs["acc_matrix"][-1]]
        retrained = [round(a, 4) for a in scores["acc_matrix"][-1]]
        if retrained != recorded:
            print(f"[HPO] WARNING: the retrained model's validation accuracies {retrained} differ from the recorded "
                  f"{recorded}: training did not repeat exactly (e.g. a different GPU or library version than when the "
                  f"run was recorded). The models saved in best_run are the retrained ones.")
        save_best_checkpoints(checkpoints, best_trial.number, best_trial.user_attrs["config"], scores)

    shutil.copy2(info_path, HPO_DIR / "best_config.json")
    print(f"✓ The best run's models and metadata are in {BEST_DIR} (nothing copied to {OUTPUT_DIR}/), "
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
    parser = argparse.ArgumentParser(description="Hyperparameter search for the Outdoors LwF specialist.")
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

    VERBOSE = False  # True prints several lines every batch, which slows the search down a lot

    # ------------------------------------------------------------------ searched switches
    # These are your previous values; the search overwrites them for every run (see apply_switches).
    DIFFERENCE_CE_DIST = True
    DIFFERENCE_CE_DIST_MODE = "difference_ce_dist_020"
    DIFFERENCE_CE_DIST_THRESHOLD = 0.1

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
            shutil.rmtree(BEST_DIR)  # models left from a search whose database was deleted
        import_previous_runs(study)
        if not any(is_original_config(t.user_attrs.get("config")) for t in study.trials):
            # The original settings are always among the runs (derived settings are not searched, so not enqueued)
            study.enqueue_trial({k: v for k, v in ORIGINAL_CONFIG.items() if k not in DERIVED_SETTINGS})
    else:
        # When resuming, offset the sampler seed so it does not re-propose the configurations it tried last time
        study.sampler = optuna.samplers.TPESampler(seed=SEED + len(study.trials))
        print(f"[HPO] Resuming study '{STUDY_NAME}' with {len(study.trials)} existing runs.")

    study.optimize(objective, n_trials=args.trials, gc_after_trial=True)

    # ------------------------------------------------------------------ results
    completed = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
    pruned = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.PRUNED,))
    reach_floor = [t for t in completed if t.user_attrs.get("acc_floor_met")]
    best_trial = study.best_trial
    carried_over_from = best_trial.user_attrs.get("previous_run")

    print(f"\n{'#' * 120}")
    print(f"Search finished: {len(completed)} completed ({len(reach_floor)} reach the {ACC_FLOOR}% ACC floor), "
          f"{len(pruned)} pruned, {len(study.trials)} total runs.")
    if not reach_floor:
        print(f"WARNING: no run has reached the {ACC_FLOOR}% validation ACC floor. The best run below is the one closest "
              f"to it, not the best-balanced run. Add more runs or lower ACC_FLOOR.")
    print(f"Best run: #{best_trial.number}"
          + (f" (carried over: {carried_over_from})" if carried_over_from is not None else "")
          + f" | balance {best_trial.user_attrs['balance']:.2f} | final ACC {best_trial.user_attrs['final_acc']:.2f}% "
          f"| AIA {best_trial.user_attrs['aia']:.2f}% | BWT {best_trial.user_attrs['bwt']:+.2f}% (validation)")
    print(f"  validation accuracy after each experience: {best_trial.user_attrs['acc_matrix']}")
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
    print('Training completed WITH LwFTrainer')
