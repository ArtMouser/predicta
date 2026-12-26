"""
Model Selector Module
Robust model selection logic with sequence-agnostic matching
"""

import os
import re
from pathlib import Path


def determine_ml_type(north_ad, west_ad, south_ad, east_ad, insulation, glazing_type):
    """
    Determine ml_type based on adiabatic conditions and material properties
    
    Args:
        north_ad, west_ad, south_ad, east_ad: float (0-1) adiabatic ratios
        insulation: float (0.02-0.06) insulation thickness
        glazing_type: int (0 or 1) glazing type
        
    Returns:
        str: ml_type (e.g., "2_nw_005_1")
    """
    # Convert adiabatic values to binary (0 = outdoor, 1 = adiabatic)
    n = 1 if north_ad == 1 else 0
    w = 1 if west_ad == 1 else 0
    s = 1 if south_ad == 1 else 0
    e = 1 if east_ad == 1 else 0
    
    # Count outdoor sides
    outdoor_count = 4 - (n + w + s + e)
    
    # Determine side letters based on outdoor walls
    side_letters = ""
    if n == 0: side_letters += "n"
    if w == 0: side_letters += "w"
    if s == 0: side_letters += "s"
    if e == 0: side_letters += "e"
    
    # Special case: all adiabatic
    if outdoor_count == 0:
        num_sides = 0
        side_letters = "0"
    # Special case: 1 side outdoor
    elif outdoor_count == 1:
        num_sides = 1
    # Special case: opposite sides (ns or we)
    elif outdoor_count == 2:
        if (n == 0 and s == 0) or (w == 0 and e == 0):
            num_sides = 2
        else:
            num_sides = 2
    # Special case: 3 sides outdoor
    elif outdoor_count == 3:
        num_sides = 3
    # All sides outdoor
    else:
        num_sides = 4
        side_letters = "ensw"  # Standard order for 4 sides
    
    # Map insulation to string format used in filenames
    # Filenames use:
    #   0m (no insulation) -> "0"
    #   0.025m -> "0025"
    #   0.05m -> "005"
    ins_str = ""
    if abs(insulation - 0.0) < 0.001:
        ins_str = "0"
    elif abs(insulation - 0.025) < 0.001:
        ins_str = "0025"
    elif abs(insulation - 0.05) < 0.001:
        ins_str = "005"
    else:
        # Default to closest valid value
        if insulation < 0.0125:
            ins_str = "0"
        elif insulation < 0.0375:
            ins_str = "0025"
        else:
            ins_str = "005"
    
    # Glazing index is direct
    glz_idx = int(glazing_type)
    
    # Format ml_type
    if num_sides == 0:
        ml_type = f"0_0_{ins_str}_{glz_idx}"
    else:
        ml_type = f"{num_sides}_{side_letters}_{ins_str}_{glz_idx}"
    
    return ml_type


def parse_ml_type(ml_type):
    """
    Parse ml_type into components for matching
    
    Args:
        ml_type: string like "2_nw_005_1" or "2_nw_0_1"
        
    Returns:
        tuple: (num_sides, side_letters_set, ins_str, glz_idx)
        Example: "2_nw_0_1" -> (2, {'n','w'}, "0", 1)
    """
    parts = ml_type.split("_")
    
    if len(parts) < 4:
        raise ValueError(f"Invalid ml_type format: {ml_type}")
    
    num_sides = int(parts[0])
    side_letters = parts[1]
    ins_str = parts[2]  # Keep as string for direct matching
    glz_idx = int(parts[3])
    
    # Convert side letters to set for order-agnostic matching
    side_letters_set = set(side_letters) if side_letters != "0" else set()
    
    return num_sides, side_letters_set, ins_str, glz_idx


def parse_model_filename(filename):
    """
    Parse model filename to extract matching components
    
    Args:
        filename: model filename like "ANN_2_nw_005_1_...EUI..."
        
    Returns:
        tuple: (num_sides, side_letters_set, ins_str, glz_idx, metric) or None
    """
    # Pattern: ANN_<num>_<sides>_<ins>_<glz>_...
    pattern = r'ANN_(\d+)_([a-z0-9]+)_(\d+)_(\d+)_.*_(EUI|TA)_'
    match = re.search(pattern, filename)
    
    if not match:
        return None
    
    num_sides = int(match.group(1))
    side_letters = match.group(2)
    ins_str = match.group(3)  # Keep as string
    glz_idx = int(match.group(4))
    metric = match.group(5)
    
    # Convert side letters to set
    side_letters_set = set(side_letters) if side_letters != "0" else set()
    
    return num_sides, side_letters_set, ins_str, glz_idx, metric


def find_model_file(models_dir, ml_type, metric):
    """
    Find model file using sequence-agnostic matching
    
    Args:
        models_dir: path to models directory
        ml_type: string like "2_nw_0_1"
        metric: "EUI" or "TA"
        
    Returns:
        str: full path to .pth file or None if not found
    """
    # Parse the target ml_type
    try:
        target_sides, target_letters, target_ins, target_glz = parse_ml_type(ml_type)
    except ValueError as e:
        print(f"Error parsing ml_type '{ml_type}': {e}")
        return None
    
    # Search all .pth files in models directory
    models_path = Path(models_dir)
    if not models_path.exists():
        print(f"Models directory not found: {models_dir}")
        return None
    
    matching_files = []
    
    for pth_file in models_path.glob("*.pth"):
        filename = pth_file.name
        parsed = parse_model_filename(filename)
        
        if parsed is None:
            continue
        
        file_sides, file_letters, file_ins, file_glz, file_metric = parsed
        
        # Check all matching criteria
        if (file_sides == target_sides and
            file_letters == target_letters and  # Set comparison (order-agnostic)
            file_ins == target_ins and
            file_glz == target_glz and
            file_metric == metric):
            
            matching_files.append(str(pth_file))
    
    if not matching_files:
        print(f"No model found for ml_type='{ml_type}', metric='{metric}'")
        print(f"  Searched in: {models_dir}")
        print(f"  Looking for: sides={target_sides}, letters={target_letters}, ins={target_ins}, glz={target_glz}")
        return None
    
    if len(matching_files) > 1:
        print(f"Warning: Multiple models found for ml_type='{ml_type}', metric='{metric}'")
        print(f"  Using first match: {matching_files[0]}")
    
    return matching_files[0]


def get_ml_type_from_zone_data(zone_data):
    """
    Extract ml_type from zone data dictionary
    Automatically snaps insulation to nearest available model value
    
    Args:
        zone_data: dict with adiabatic values, insulation, and glazing_type
        
    Returns:
        str: ml_type
    """
    # Snap insulation to nearest available model
    insulation = zone_data["insulation"]
    available_insulation = [0.0, 0.025, 0.05]
    snapped_insulation = min(available_insulation, key=lambda x: abs(x - insulation))
    
    return determine_ml_type(
        zone_data["north_adiabatic"],
        zone_data["west_adiabatic"],
        zone_data["south_adiabatic"],
        zone_data["east_adiabatic"],
        snapped_insulation,  # Use snapped value
        zone_data["glazing_type"]
    )


# Test function
def test_model_selector():
    """Test model selection logic"""
    print("Testing model selector...")
    
    # Test ml_type determination
    test_cases = [
        # (n, w, s, e, ins, glz, expected)
        (1, 1, 1, 1, 0.04, 1, "0_0"),  # All adiabatic
        (0, 1, 1, 1, 0.04, 1, "1_n"),  # North only
        (0, 0, 1, 1, 0.04, 1, "2_nw"), # North and West
        (0, 1, 0, 1, 0.04, 1, "2_ns"), # North and South (opposite)
        (0, 0, 0, 1, 0.04, 1, "3_nws"),# Three sides
        (0, 0, 0, 0, 0.04, 1, "4_ensw"), # All sides
    ]
    
    for n, w, s, e, ins, glz, expected_pattern in test_cases:
        ml_type = determine_ml_type(n, w, s, e, ins, glz)
        print(f"  n={n}, w={w}, s={s}, e={e} -> {ml_type} (expect: {expected_pattern}*)")
    
    # Test parsing
    print("\nTesting ml_type parsing...")
    test_types = ["2_nw_0_1", "2_we_0_1", "4_ensw_0_1", "1_n_0_0"]
    for mt in test_types:
        parsed = parse_ml_type(mt)
        print(f"  {mt} -> sides={parsed[0]}, letters={parsed[1]}, ins={parsed[2]}, glz={parsed[3]}")
    
    # Test filename parsing
    print("\nTesting filename parsing...")
    test_filenames = [
        "ANN_2_nw_005_1_11.45max_0.36mae_0.65mape_0.996r2_6x209_172_38_71_30_37_TA_sscsrsv.pth",
        "ANN_2_we_0_1_10.44max_0.36mae_0.67mape_0.996r2_6x209_172_38_71_30_37_TA_sscsrsv.pth",
        "ANN_1_e_0_0_5.76max_0.071mae_0.335mape_0.998r2_4x176_109_187_106_EUI_sscsrsv.pth"
    ]
    for fn in test_filenames:
        parsed = parse_model_filename(fn)
        if parsed:
            print(f"  {fn[:50]}... -> sides={parsed[0]}, letters={parsed[1]}, metric={parsed[4]}")


if __name__ == "__main__":
    test_model_selector()

