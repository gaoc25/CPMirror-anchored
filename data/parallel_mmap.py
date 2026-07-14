import os
import shutil
from tqdm import tqdm
import tempfile
from utils.parallel_func import parallel_func
from data.mmap_dataset import create_mmap


def create_mmap_parallel(iterator, out_dir, total_len, n_processes=8, chunk_size=None):
    """Create mmap dataset in parallel
    
    Args:
        iterator: Data iterator yielding (_id, x, properties, entry_idx)
        out_dir: Output directory
        total_len: Total number of data items
        n_processes: Number of processes to use
        chunk_size: Number of items per process, auto-calculated if None
    """
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
        
    # Determine chunk size if not specified
    if chunk_size is None:
        chunk_size = max(1, total_len // n_processes)
    
    # Create temporary directories
    temp_dirs = []
    for i in range(n_processes):
        temp_dir = os.path.join(tempfile.gettempdir(), f"mmap_temp_{os.getpid()}_{i}")
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
        os.makedirs(temp_dir)
        temp_dirs.append(temp_dir)
    
    # Instead of preparing all chunks in advance, we'll directly distribute tasks
    # Create task generator that yields (chunk_idx, items_batch) without storing all items
    def task_generator():
        current_chunk = []
        current_chunk_idx = 0
        
        for idx, item in enumerate(iterator):
            # Assign item to current chunk
            current_chunk.append(item)
            
            # If chunk is full or it's the last item, yield the chunk
            if len(current_chunk) >= chunk_size or idx == total_len - 1:
                chunk_idx = min(current_chunk_idx, n_processes - 1)
                yield (chunk_idx, current_chunk)
                current_chunk = []
                current_chunk_idx += 1
    
    # Define processing function for each chunk
    def process_chunk(chunk_data):
        chunk_idx, chunk_items = chunk_data
        temp_dir = temp_dirs[chunk_idx]
        
        def chunk_iterator():
            for item in chunk_items:
                yield item
        
        create_mmap(chunk_iterator(), temp_dir, len(chunk_items), commit_batch=10000)
        return temp_dir
    
    # Process all chunks in parallel
    print(f"Processing data in parallel using {n_processes} processes...")
    temp_dirs_used = list(parallel_func(process_chunk, task_generator(), n_cpus=n_processes))
    
    # Merge all temporary mmap files
    print("Merging temporary files...")
    data_file_path = os.path.join(out_dir, 'data.bin')
    index_file_path = os.path.join(out_dir, 'index.txt')
    
    # Merge data files and update index offsets
    with open(data_file_path, 'wb') as out_data:
        offset = 0
        with open(index_file_path, 'w') as out_index:
            for temp_dir in tqdm(temp_dirs_used, desc="Merging files"):
                temp_data_path = os.path.join(temp_dir, 'data.bin')
                temp_index_path = os.path.join(temp_dir, 'index.txt')
                
                # Skip empty temp directories
                if not os.path.exists(temp_data_path) or not os.path.exists(temp_index_path):
                    continue
                
                temp_data_size = os.path.getsize(temp_data_path)
                
                # Copy data
                with open(temp_data_path, 'rb') as in_data:
                    out_data.write(in_data.read())
                
                # Update index offsets
                with open(temp_index_path, 'r') as in_index:
                    for line in in_index:
                        parts = line.strip().split('\t')
                        if len(parts) >= 3:
                            start = int(parts[1]) + offset
                            end = int(parts[2]) + offset
                            remaining_parts = '\t'.join(parts[3:])
                            out_index.write(f"{parts[0]}\t{start}\t{end}\t{remaining_parts}\n")
                
                offset += temp_data_size
    
    # Clean up temporary files
    print("Cleaning up temporary files...")
    for temp_dir in temp_dirs:
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
    
    print(f"Parallel mmap creation completed! Output directory: {out_dir}")