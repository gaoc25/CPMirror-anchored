import argparse
import os
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

def invert_coordinates(input_file, output_file):
    """
    Invert the XYZ coordinates of atoms in a PDB file (central symmetry transformation)
    
    Args:
        input_file (str): Path to input PDB file
        output_file (str): Path to output PDB file
    """
    try:
        with open(input_file, 'r') as f:
            lines = f.readlines()
        
        modified_lines = []
        for line in lines:
            line_strip = line.strip()
            if line_strip.startswith(('ATOM', 'HETATM', 'TER')):
                # Extract and validate coordinates
                x_str = line[30:38].strip()
                y_str = line[38:46].strip()
                z_str = line[46:54].strip()
                
                if not all([x_str, y_str, z_str]):
                    modified_lines.append(line)
                    continue
                
                # Invert coordinates
                x = -float(x_str)
                y = -float(y_str)
                z = -float(z_str)
                
                # Format coordinates back to PDB standard (8 characters, 3 decimal places)
                x_formatted = f"{x:8.3f}"
                y_formatted = f"{y:8.3f}"
                z_formatted = f"{z:8.3f}"
                
                # Reconstruct the line
                modified_line = line[:30] + x_formatted + y_formatted + z_formatted + line[54:]
                modified_lines.append(modified_line)
            else:
                modified_lines.append(line)
        
        # Write output file
        with open(output_file, 'w') as f:
            f.writelines(modified_lines)
            
    except Exception as e:
        print(f"Error processing file {input_file}: {str(e)}")
        raise

def process_single_file(args):
    """Helper function for parallel processing"""
    input_file, output_file = args
    invert_coordinates(input_file, output_file)
    return input_file

def process_files(input_path, output_path, subfolder=False, max_workers=None):
    """
    Process single file or batch process files in a directory (and subdirectories if enabled)
    
    Args:
        input_path (str): Input file or directory path
        output_path (str): Output file or directory path
        subfolder (bool): If True, traverse all subfolders of the input directory
        max_workers (int): Number of parallel processes to use (None = use all cores)
    """
    # Check if input is a directory
    if os.path.isdir(input_path):
        # Ensure output directory exists
        os.makedirs(output_path, exist_ok=True)
        
        file_tasks = []
        # Collect PDB files, including subfolders if enabled
        if subfolder:
            for root, _, files in os.walk(input_path):
                for file in files:
                    if file.lower().endswith('.pdb'):
                        input_file = os.path.join(root, file)
                        # Create corresponding output directory structure
                        relative_path = os.path.relpath(root, input_path)
                        output_dir = os.path.join(output_path, relative_path)
                        os.makedirs(output_dir, exist_ok=True)
                        # Add 'mirror' suffix to output filename
                        name, ext = os.path.splitext(file)
                        output_filename = f"{name}_mirror{ext}"
                        output_file = os.path.join(output_dir, output_filename)
                        file_tasks.append((input_file, output_file))
        else:
            # Only process files in the current directory
            for file in os.listdir(input_path):
                file_path = os.path.join(input_path, file)
                if os.path.isfile(file_path) and file.lower().endswith('.pdb'):
                    input_file = file_path
                    output_dir = output_path
                    os.makedirs(output_dir, exist_ok=True)
                    # Add 'mirror' suffix to output filename
                    name, ext = os.path.splitext(file)
                    output_filename = f"{name}_mirror{ext}"
                    output_file = os.path.join(output_dir, output_filename)
                    file_tasks.append((input_file, output_file))
        
        # Process files in parallel with progress bar
        if file_tasks:
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                # Submit all tasks
                futures = {executor.submit(process_single_file, task): task for task in file_tasks}
                
                # Track progress with tqdm
                for future in tqdm(as_completed(futures), total=len(futures), desc="Processing files"):
                    try:
                        future.result()  # Get result to catch exceptions
                    except Exception as e:
                        input_file = futures[future][0]
                        print(f"Error processing {input_file}: {str(e)}")
    
    # Input is a single file
    elif os.path.isfile(input_path):
        # Check if input file is a PDB file
        if not input_path.lower().endswith('.pdb'):
            raise ValueError(f"Input file '{input_path}' is not a PDB file (.pdb)")
            
        # Ensure output directory exists if output path includes directory
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        
        invert_coordinates(input_path, output_path)
    
    else:
        raise ValueError(f"Input path '{input_path}' is not a valid file or directory")

def main():
    parser = argparse.ArgumentParser(description='Invert all coordinates in PDB files relative to the origin (central symmetry transformation) with parallel processing')
    parser.add_argument('-i', '--input', required=True, help='Input PDB file path or directory path')
    parser.add_argument('-o', '--output', required=True, help='Output PDB file path or directory path')
    parser.add_argument('--subfolder', action='store_true', help='If set, traverse all subfolders of the input directory')
    parser.add_argument('-j', '--jobs', type=int, default=None, help=f'Number of parallel processes to use (default: all available cores)')
    
    args = parser.parse_args()
    
    # Validate input path exists
    if not os.path.exists(args.input):
        parser.error(f"Input path '{args.input}' does not exist")
    
    process_files(args.input, args.output, args.subfolder, args.jobs)

if __name__ == "__main__":
    # Required for Windows multiprocessing
    import multiprocessing
    multiprocessing.freeze_support()
    main()
