import torch
import argparse

def load_checkpoint(checkpoint_path):
    return torch.load(checkpoint_path, map_location='cpu', weights_only=False)

def check_model_compatibility(ckpt1, ckpt2):
    """Check if two models have the same architecture"""
    keys1 = set(ckpt1['model'].keys())
    keys2 = set(ckpt2['model'].keys())
    
    if keys1 != keys2:
        print("Models have different architectures!")
        print("Keys unique to first model:", keys1 - keys2)
        print("Keys unique to second model:", keys2 - keys1)
        return False
    return True

def merge_checkpoints(ckpt1_path, ckpt2_path, output_path):
    # Load checkpoints
    print(f"Loading checkpoint 1 from {ckpt1_path}")
    ckpt1 = load_checkpoint(ckpt1_path)
    print(f"Loading checkpoint 2 from {ckpt2_path}")
    ckpt2 = load_checkpoint(ckpt2_path)
    
    # Check compatibility
    if not check_model_compatibility(ckpt1, ckpt2):
        raise ValueError("Models are not compatible for merging!")
    
    # Create merged checkpoint
    merged_ckpt = {}
    for key in ckpt1.keys():
        if key == 'model':
            merged_ckpt[key] = {}
            for param_name in ckpt1[key].keys():
                # Average the weights
                print(param_name)
                if ckpt1[key][param_name].dtype.is_floating_point:

                    l2_distance = torch.norm(ckpt1[key][param_name]- ckpt2[key][param_name], p=2)
                    print(l2_distance)
                
                    merged_ckpt[key][param_name] = (ckpt1[key][param_name] + ckpt2[key][param_name]) / 2
                else :
                    merged_ckpt[key][param_name] = ckpt1[key][param_name]
        else:
            # For non-model keys (metadata, etc.), keep values from first checkpoint
            merged_ckpt[key] = ckpt1[key]
    
    # Save merged checkpoint
    print(f"Saving merged checkpoint to {output_path}")
    torch.save(merged_ckpt, output_path)
    print("Merge completed successfully!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge two model checkpoints")
    parser.add_argument("--ckpt1", type=str, required=True, help="Path to first checkpoint")
    parser.add_argument("--ckpt2", type=str, required=True, help="Path to second checkpoint")
    parser.add_argument("--output", type=str, required=True, help="Path to save merged checkpoint")
    
    args = parser.parse_args()
    
    merge_checkpoints(args.ckpt1, args.ckpt2, args.output)