import os
from pathlib import Path

def inspect_dataset(root_dir):
    mapping_clues = {}
    unique_ids = set()
    
    for dirpath, dirnames, filenames in os.walk(root_dir):
        if 'labels' in Path(dirpath).parts:
            for f in filenames:
                if f.endswith('.txt'):
                    path = Path(dirpath) / f
                    try:
                        with open(path, 'r') as file:
                            lines = file.readlines()
                            ids = [line.split()[0] for line in lines if line.strip()]
                            unique_ids.update(ids)
                            
                            # Log clues from filename
                            clue = None
                            if 'helmet' in f.lower() or 'hardhat' in f.lower(): clue = 'helmet'
                            elif 'vest' in f.lower(): clue = 'vest'
                            elif 'shoe' in f.lower() or 'boot' in f.lower(): clue = 'shoe'
                            
                            if clue:
                                for id_ in ids:
                                    if id_ not in mapping_clues: mapping_clues[id_] = set()
                                    mapping_clues[id_].add(clue)
                    except:
                        pass
    
    print(f"Unique Class IDs found: {sorted(list(unique_ids), key=int)}")
    print("\nMapping Clues from Filenames:")
    for id_, clues in mapping_clues.items():
        print(f"Class {id_}: {clues}")

if __name__ == "__main__":
    inspect_dataset(r'c:\Users\Osama\Desktop\ppe_project\ppe_project\dataset')
