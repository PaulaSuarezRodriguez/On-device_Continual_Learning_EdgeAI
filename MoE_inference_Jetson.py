import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ResNet20_DynamicModel_Jetson import ResNet20_DynamicModel
from MoE_pipeline_Jetson import (
    GlobalSpecialistModel,
    EXPERT_ORDER, last_experience_test_loader, first_experience_test_loader, middle_experience_test_loader, test_loader,
    evaluate_global_specialist_model_per_experience, outdoors_loader, nature_loader, people_loader, objects_and_vehicles_loader
)

# Fixed expert ordering -- used by the lookup, training, and forward()
EXPERT_ORDER = ["outdoors", "nature", "people", "objects_and_vehicles"]
NUM_EXPERTS = len(EXPERT_ORDER)

# Reconstruct each specialist's actual classifier size
def create_specialist(name, state_dict):
    num_outputs = int(
        state_dict[f"{name}.linear.weight"].shape[0]
    )
    return ResNet20_DynamicModel(
        num_classes=num_outputs
    )

def load_global_moe(model_path, device="cpu"):

    # Load from the checkpoint file
    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    # Support both new checkpoints and old state_dict files
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        config = checkpoint.get("config", {})
        experience_mapping = checkpoint["experience_mapping"]
    else:
        state_dict = checkpoint
        config = {}

    if config.get("expert_order", EXPERT_ORDER) != EXPERT_ORDER:
        raise ValueError("Expert ordering is incompatible.")

    # Recover specialist-to-global mappings
    outdoors_indices = state_dict["outdoors_indices"]
    nature_indices = state_dict["nature_indices"]
    people_indices = state_dict["people_indices"]
    objects_indices = state_dict[
        "objects_and_vehicles_indices"
    ]

    outdoors_model = create_specialist("outdoors", state_dict)
    nature_model = create_specialist("nature", state_dict)
    people_model = create_specialist("people", state_dict)
    objects_model = create_specialist("objects_and_vehicles", state_dict)

    # Reconstruct the gating network, if present
    if "gate.linear.weight" in state_dict:
        gate_outputs = int(
            state_dict["gate.linear.weight"].shape[0]
        )
        gate = ResNet20_DynamicModel(
            num_classes=gate_outputs
        )
    else:
        gate = None

    # Recover global output size
    all_indices = torch.cat([
        outdoors_indices,
        nature_indices,
        people_indices,
        objects_indices
    ])

    num_classes = config.get(
        "num_classes",
        int(all_indices.max().item()) + 1
    )

    # Reconstruct the complete MoE architecture
    global_model = GlobalSpecialistModel(
        outdoors_model=outdoors_model,
        nature_model=nature_model,
        people_model=people_model,
        objects_and_vehicles_model=objects_model,

        outdoors_indices=outdoors_indices,
        nature_indices=nature_indices,
        people_indices=people_indices,
        objects_and_vehicles_indices=objects_indices,

        outdoors_num_classes=config.get(
            "outdoors_num_classes",
            len(outdoors_indices)
        ),

        nature_num_classes=config.get(
            "nature_num_classes",
            len(nature_indices)
        ),

        people_num_classes=config.get(
            "people_num_classes",
            len(people_indices)
        ),

        objects_num_classes=config.get(
            "objects_num_classes",
            len(objects_indices)
        ),

        gate=gate,
        routing=config.get("routing", "soft"),
        num_classes=num_classes
    )

    # Restore ALL trained weights and registered buffers
    global_model.load_state_dict(
        state_dict,
        strict=True
    )

    global_model = global_model.to(device)
    global_model.eval()

    return global_model, experience_mapping


if "__main__" == __name__:

    #print("Final MoE from MoE_gating_network.py :")
    #global_model, experience_mapping = load_global_moe("final_specialised_models/final_MoE_gating_network_global_model.pt", device="cuda:0")
    #global_model.eval()

    #with torch.inference_mode():
        #predictions = global_model(last_experience_test_loader)
        #evaluate_global_specialist_model_per_experience(global_model, last_experience_test_loader, experience_mapping, "Final MoE from MoE_gating_network.py", "cuda:0")

##################################################################################################################################################################
    print("MoE EXPERIENCE 0 from MoE_pipeline.py :\n")
    global_model, experience_mapping = load_global_moe("re-running_experiments_specialised_models/MoE_experience_0.pt", device="cuda:0")#global_model, experience_mapping = load_global_moe("final_specialised_models/MoE_experience_0.pt", device="cuda:0")
    global_model.eval()

    with torch.inference_mode():
        evaluate_global_specialist_model_per_experience(global_model, first_experience_test_loader, experience_mapping,"MoE EXPERIENCE 0 from MoE_pipeline.py on test set experience 0","cuda:0")

        for batch_data, batch_labels, *_ in first_experience_test_loader:
            batch_data = batch_data.to("cuda:0")

            # Run inference on the image tensor
            predictions = global_model(batch_data)
#########################################################################################################################################################
    print("MoE EXPERIENCE 1 from MoE_pipeline.py :\n")
    global_model, experience_mapping = load_global_moe("re-running_experiments_specialised_models/MoE_experience_1.pt", device="cuda:0")#global_model, experience_mapping = load_global_moe("final_specialised_models/MoE_experience_1.pt", device="cuda:0")
    global_model.eval()

    with torch.inference_mode():
        evaluate_global_specialist_model_per_experience(global_model, first_experience_test_loader, experience_mapping,"MoE EXPERIENCE 1 from MoE_pipeline.py on test set experience 0","cuda:0")
        evaluate_global_specialist_model_per_experience(global_model, middle_experience_test_loader, experience_mapping, "MoE EXPERIENCE 1 from MoE_pipeline.py on test set experience 1", "cuda:0")
        for batch_data, batch_labels, *_ in middle_experience_test_loader:
            batch_data = batch_data.to("cuda:0")

            # Run inference on the image tensor
            predictions = global_model(batch_data)

###############################################################################################################################################
    print("MoE FINAL EXPERIENCE from MoE_pipeline.py :")
    global_model, experience_mapping = load_global_moe("re-running_experiments_specialised_models/MoE_final_experience.pt", device="cuda:0")#global_model, experience_mapping = load_global_moe("final_specialised_models/MoE_final_experience.pt", device="cuda:0")
    global_model.eval()

    with torch.inference_mode():
        evaluate_global_specialist_model_per_experience(global_model, first_experience_test_loader, experience_mapping,
                                                        "MoE FINAL EXPERIENCE from MoE_pipeline.py on test set experience 0",
                                                        "cuda:0")
        evaluate_global_specialist_model_per_experience(global_model, middle_experience_test_loader, experience_mapping,
                                                        "MoE FINAL EXPERIENCE from MoE_pipeline.py on test set experience 1",
                                                        "cuda:0")
        evaluate_global_specialist_model_per_experience(global_model, last_experience_test_loader, experience_mapping,"MoE FINAL EXPERIENCE from MoE_pipeline.py on test set last experience", "cuda:0")
        evaluate_global_specialist_model_per_experience(global_model, test_loader, experience_mapping,"MoE FINAL EXPERIENCE from MoE_pipeline.py on ENTIRE TEST SET", "cuda:0")

        evaluate_global_specialist_model_per_experience(global_model, outdoors_loader, experience_mapping,
                                                        "Evaluating global model on outdoors_loader")
        evaluate_global_specialist_model_per_experience(global_model, nature_loader, experience_mapping,
                                                        "Evaluating global model on nature_loader")
        evaluate_global_specialist_model_per_experience(global_model, people_loader, experience_mapping,
                                                        "Evaluating global model on people_loader")
        evaluate_global_specialist_model_per_experience(global_model, objects_and_vehicles_loader, experience_mapping,
                                                        "Evaluating global model on objects_and_vehicles_loader")

        for batch_data, batch_labels, *_ in last_experience_test_loader:
            batch_data = batch_data.to("cuda:0")

            # Run inference on the image tensor
            predictions = global_model(batch_data)









