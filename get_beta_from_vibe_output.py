import joblib
import numpy as np
import argparse
import os

def extract_best_betas(input_path, output_folder):
    # Load VIBE processed file 
    if not os.path.exists(input_path):
        print(f"Error: Input file '{input_path}' not found.")
        return

    # Create the user-specified output folder if it doesnt exist
    os.makedirs(output_folder, exist_ok=True)

    VIBE_output_data = joblib.load(input_path)
    
    best_id = None
    max_score = -1
    best_data = None

    print(f"--- The video has {len(VIBE_output_data)} tracks ---")
    # Noise handling: The track/box that has largest area and lasts the longest frames will be selected 
    
    for box_id, data in VIBE_output_data.items():
        # Calculate Score: Area * Duration
        widths = data['bboxes'][:, 2]
        heights = data['bboxes'][:, 3]
        mean_area = np.mean(widths * heights)
        frame_count = len(data['frame_ids'])
        score = mean_area * frame_count
        
        print(f"Box {box_id}: Area={mean_area:.2f}, Frames={frame_count}")

        if score > max_score:
            max_score = score
            best_id = box_id
            best_data = data

    if best_data is not None:
        print(f"Selected Box ID {best_id}")
        
        # Get betas and average them across the sequence
        betas = best_data['betas']
        avg_beta = np.mean(betas, axis=0)
        
        #Output saving
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        filename = f"{base_name}_betas.npy"
        out_path = os.path.join(output_folder, filename)
        np.save(out_path, avg_beta)
        
        print(f"-- Averaged beta saved to: {os.path.abspath(out_path)}")
        print(f"-- Shape: {avg_beta.shape} | Dtype: {avg_beta.dtype}")
    else:
        print("No valid tracks found.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract average SMPL betas from VIBE output.")
    
    # Using -- makes these named arguments
    parser.add_argument("--input_path", required=True, help="Path to the vibe_output.pkl file")
    parser.add_argument("--output_folder", required=True, help="Folder where the .npy file should be saved")
    
    args = parser.parse_args()
    
    extract_best_betas(args.input_path, args.output_folder)