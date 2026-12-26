"""
Predicta Backend - Main Interface
Entry point for C# component to call Python backend
"""

import hashlib
import json
import logging
import os
import sys
import traceback
from honeybee.model import Model
from honeybee.shade import Shade

_LOG_FORMAT = ('[%(asctime)s.%(msecs)03d] %(levelname)-7s '
               'tid=%(thread)-6d pid=%(process)-6d '
               '[%(name)-15s] %(message)s')
_LOG_DATEFMT = '%H:%M:%S'


def setup_logging():
    """Configure Python logging.

    - Always mirrors the existing stdout stream (captured by the C# component
      into the in-memory LogManager buffer).
    - When PREDICTA_LOG_FILE is set by the C# PythonManager, also attaches a
      file handler that writes to the same file C# uses so events from both
      layers interleave chronologically. When unset, no file logging occurs.
    """
    logging.basicConfig(
        level=logging.DEBUG,
        format=_LOG_FORMAT,
        datefmt=_LOG_DATEFMT,
        stream=sys.stdout,
    )
    log_path = os.environ.get('PREDICTA_LOG_FILE') or ''
    if not log_path:
        return
    root = logging.getLogger()
    if any(isinstance(h, logging.FileHandler)
           and getattr(h, 'baseFilename', '') == os.path.abspath(log_path)
           for h in root.handlers):
        return
    handler = logging.FileHandler(log_path, mode='a', encoding='utf-8', delay=False)
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATEFMT))
    root.addHandler(handler)


setup_logging()
logger = logging.getLogger('predicta_backend')


def _hash_str(value):
    """Short SHA1 digest used to identify inputs/outputs in traces."""
    return hashlib.sha1((value or '').encode('utf-8', errors='replace')).hexdigest()[:16]


def _trace(event, **fields):
    """Emit a structured trace line; never raises."""
    try:
        parts = [event]
        parts.extend(f"{k}={v}" for k, v in fields.items())
        logger.debug(' '.join(parts))
    except Exception:
        pass

try:
    from .m2dc import process_model
    from .model_selector import get_ml_type_from_zone_data, find_model_file
    from .model_manager import get_model_manager, verify_numpy_bridge
except ImportError:
    from m2dc import process_model
    from model_selector import get_ml_type_from_zone_data, find_model_file
    from model_manager import get_model_manager, verify_numpy_bridge


def verify_environment():
    """
    Verify the Python environment can actually run predictions.
    Called from C# PythonManager at startup (and available for diagnostics).

    Importing torch/loading model weights succeeds even when the NumPy bridge
    is broken (e.g. NumPy 2.x with torch built against 1.x), so this runs a
    real tensor->numpy round trip.

    Returns:
        dict: {'ok': bool, 'error': str, 'numpy_version': str,
               'torch_version': str, 'fix_command': str}
    """
    info = {'ok': True, 'error': '', 'numpy_version': '',
            'torch_version': '', 'fix_command': ''}
    try:
        import numpy
        import torch
        info['numpy_version'] = numpy.__version__
        info['torch_version'] = torch.__version__
        verify_numpy_bridge()
        logger.info('verify_environment OK: numpy=%s torch=%s',
                    info['numpy_version'], info['torch_version'])
    except Exception as e:
        info['ok'] = False
        info['error'] = f'{type(e).__name__}: {e}'
        info['fix_command'] = 'pip install "numpy>=1.24,<2"'
        logger.error('verify_environment FAILED: %s', info['error'])
    return info


def process_and_predict(hb_model_json, shades_json, context_json, insulation, glazing_type, models_dir):
    """
    Main pipeline function called from C#
    
    Args:
        hb_model_json: Honeybee model as JSON string (from to_dict())
        shades_json: List of Honeybee shades as JSON string
        context_json: List of context shades as JSON string
        insulation: float (0.02-0.06)
        glazing_type: int (0 or 1)
        models_dir: path to models folder
        
    Returns:
        List of dicts: [{'eui': float, 'ta': float, 'area': float}, ...]
    """
    solve_id = os.environ.get('PREDICTA_SOLVE_ID', '-')
    input_hash = _hash_str(
        (hb_model_json or '') + '|' + (shades_json or '') + '|' + (context_json or '')
        + f'|{insulation}|{glazing_type}'
    )
    _trace('process_and_predict.begin', solve=solve_id, hash=input_hash)
    try:
        # Initialize ModelManager if not already done
        manager = get_model_manager()
        if not manager.is_initialized():
            print("Initializing ModelManager...")
            manager.initialize(models_dir)
            print(f"ModelManager initialized with device: {manager.get_device()}")
        
        # Deserialize Honeybee objects from JSON
        print("Deserializing Honeybee model...")
        model_dict = json.loads(hb_model_json)
        hb_model = Model.from_dict(model_dict)
        
        # Deserialize shades
        shades = []
        if shades_json and shades_json != "[]":
            shades_list = json.loads(shades_json)
            for shade_dict in shades_list:
                shades.append(Shade.from_dict(shade_dict))
        
        # Deserialize context
        context = []
        if context_json and context_json != "[]":
            context_list = json.loads(context_json)
            for context_dict in context_list:
                context.append(Shade.from_dict(context_dict))
        
        print(f"Processing model with {len(hb_model.rooms)} rooms...")
        _trace('m2dc.begin', solve=solve_id, rooms=len(hb_model.rooms))
        
        # Run M2DC to extract zone features
        zones_data = process_model(hb_model, shades, context, insulation, glazing_type)
        
        _trace('m2dc.end', solve=solve_id, zones=len(zones_data))
        print(f"Extracted features for {len(zones_data)} zones")
        print(f"M2DC returned {len(zones_data)} zone data dictionaries")
        
        # Process each zone
        results = []
        zone_errors = []  # [(zone_number, error_text), ...]
        for i, zone_data in enumerate(zones_data):
            try:
                print(f"\n=== Zone {i+1}/{len(zones_data)} ===")
                logger.debug(f"Zone data keys: {zone_data.keys()}")
                
                # Determine ml_type
                ml_type = get_ml_type_from_zone_data(zone_data)
                print(f"Zone {i+1}: ml_type={ml_type}, area={zone_data['area']:.2f}m²")
                
                # Find model files
                eui_model_path = find_model_file(models_dir, ml_type, "EUI")
                ta_model_path = find_model_file(models_dir, ml_type, "TA")
                
                logger.debug(f"EUI model path: {eui_model_path}")
                logger.debug(f"TA model path: {ta_model_path}")
                
                if eui_model_path is None:
                    logger.warning(f"No EUI model found for zone {i+1}, ml_type={ml_type}")
                    eui_prediction = None
                else:
                    # Prepare input features
                    input_features = prepare_input_features(zone_data, ml_type)
                    model_filename = os.path.basename(eui_model_path)
                    print(f"Zone {i+1} EUI: model={model_filename[:50]}")
                    print(f"Zone {i+1} EUI: features({len(input_features)})={[round(f, 3) for f in input_features]}")
                    
                    # Predict EUI
                    eui_prediction = manager.predict(eui_model_path, input_features)
                    print(f"Zone {i+1} EUI: prediction={eui_prediction:.2f}")
                
                if ta_model_path is None:
                    logger.warning(f"No TA model found for zone {i+1}, ml_type={ml_type}")
                    ta_prediction = None
                else:
                    # Prepare input features (same as EUI)
                    input_features = prepare_input_features(zone_data, ml_type)
                    
                    # Predict TA
                    ta_prediction = manager.predict(ta_model_path, input_features)
                    print(f"Zone {i+1} TA: prediction={ta_prediction:.2f}%")
                
                # Collect results
                result_entry = {
                    'eui': eui_prediction if eui_prediction is not None else 0.0,
                    'ta': ta_prediction if ta_prediction is not None else 0.0,
                    'area': zone_data['area'],
                    'error': ''
                }
                results.append(result_entry)

                # Safe logging with None handling
                eui_str = f"{eui_prediction:.2f}" if eui_prediction is not None else "N/A"
                ta_str = f"{ta_prediction:.2f}%" if ta_prediction is not None else "N/A"
                logger.info(f"Zone {i+1} complete: EUI={eui_str}, TA={ta_str}")

            except Exception as e:
                # NaN (not 0.0) so failed zones are visibly invalid downstream,
                # and 'error' so the C# component can surface what went wrong.
                err_text = f"{type(e).__name__}: {e}"
                logger.error(f"Error processing zone {i+1}: {err_text}", exc_info=True)
                print(f"Zone {i+1} FAILED: {err_text}")
                zone_errors.append((i + 1, err_text))
                results.append({
                    'eui': float('nan'),
                    'ta': float('nan'),
                    'area': zone_data.get('area', 0.0),
                    'error': err_text
                })

        if zone_errors and len(zone_errors) == len(zones_data):
            # Every zone failed - almost certainly an environment/model problem,
            # not a data problem. Fail loudly instead of returning garbage.
            first_zone, first_err = zone_errors[0]
            raise RuntimeError(
                f"All {len(zones_data)} zones failed to predict. "
                f"First error (zone {first_zone}): {first_err}"
            )
        if zone_errors:
            logger.warning(
                f"{len(zone_errors)}/{len(zones_data)} zones failed to predict; "
                f"EUI/TA set to NaN for those zones. "
                f"First error (zone {zone_errors[0][0]}): {zone_errors[0][1]}")
        
        print(f"\n=== RESULTS SUMMARY ===")
        print(f"Total results being returned: {len(results)}")
        print(f"Results list length: {len(results)}")
        for idx, res in enumerate(results):
            print(f"  Result[{idx}]: EUI={res['eui']:.2f}, TA={res['ta']:.2f}%, Area={res['area']:.2f}m²")

        out_hash = _hash_str(
            '|'.join(f"{r['eui']:.6f};{r['ta']:.6f};{r['area']:.6f}" for r in results)
        )
        summary = building_summary(results)
        msg = "Building summary: TA mean %.3f | TA area-weighted %.3f | EUI mean %.3f | EUI area-weighted %.3f (%d/%d zones, %.1f m2)" % (
            summary['ta_mean'], summary['ta_area_weighted'], summary['eui_mean'], summary['eui_area_weighted'], summary['n_valid'], summary['n_zones'], summary['floor_area'])
        print(msg)
        logger.info(msg)
        _trace('building_summary', solve=solve_id, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary.items()})
        record_solve(solve_id, input_hash, out_hash, insulation, glazing_type, results, summary)
        _trace('process_and_predict.end',
               solve=solve_id, hash=input_hash, out_hash=out_hash, zones=len(results))
        return results
        
    except Exception as e:
        logger.exception('process_and_predict.failed solve=%s hash=%s', solve_id, input_hash)
        print(f"Error in process_and_predict: {e}")
        traceback.print_exc()
        raise


def building_summary(results):
    """Building-level values from the per-zone results: TA and EUI as unweighted zone means (the GA definitions'
    current wiring for TA) and as floor-area-weighted means (the definitions' wiring for EUI; proposed for TA).
    Zones with NaN (failed) are skipped. Returns a dict; written to PREDICTA_SUMMARY_FILE when that variable is set."""
    import math as _math
    ok = [r for r in results if r.get('area', 0) > 0 and not (_math.isnan(r['ta']) or _math.isnan(r['eui']))]
    area = sum(r['area'] for r in ok)
    summary = {
        'n_zones': len(results), 'n_valid': len(ok), 'floor_area': area,
        'ta_mean': (sum(r['ta'] for r in ok) / len(ok)) if ok else float('nan'),
        'ta_area_weighted': (sum(r['ta'] * r['area'] for r in ok) / area) if area else float('nan'),
        'eui_mean': (sum(r['eui'] for r in ok) / len(ok)) if ok else float('nan'),
        'eui_area_weighted': (sum(r['eui'] * r['area'] for r in ok) / area) if area else float('nan'),
    }
    path = os.environ.get('PREDICTA_SUMMARY_FILE')
    if path:
        try:
            with open(path, 'w') as f:
                json.dump(summary, f)
        except Exception as e:  # never fail a solve because of the summary file
            logger.warning('building_summary: could not write %s: %s', path, e)
    return summary


def _record_file():
    """Path of the per-solve record file: environment variable PREDICTA_RECORD_FILE, else a `RECORD_FILE=<path>` line in
    %APPDATA%/Predicta/config.txt, else None (no record)."""
    path = os.environ.get('PREDICTA_RECORD_FILE')
    if path:
        return path.strip()
    try:
        cfg = os.path.join(os.environ.get('APPDATA', ''), 'Predicta', 'config.txt')
        if os.path.isfile(cfg):
            for line in open(cfg, encoding='utf-8', errors='replace'):
                line = line.strip()
                if line.startswith('RECORD_FILE='):
                    return line[len('RECORD_FILE='):].strip() or None
    except Exception:
        pass
    return None


def record_solve(solve_id, input_hash, out_hash, insulation, glazing_type, results, summary):
    """Append one JSON line per solve to the record file (machine-readable, independent of the log): time, solve id,
    input/output hashes, inputs, building summary and every zone's EUI, TA and area in zone order. The join key to a
    Wallacei individual is the pair (eui_area_weighted, ta_mean), the component's building outputs. Never raises."""
    path = _record_file()
    if not path:
        return
    try:
        import datetime as _dt
        rec = {'time': _dt.datetime.now().isoformat(timespec='milliseconds'), 'pid': os.getpid(), 'solve': solve_id,
               'input_hash': input_hash, 'out_hash': out_hash, 'insulation': insulation, 'glazing_type': glazing_type,
               'summary': summary, 'zones': [[r['eui'], r['ta'], r['area']] for r in results]}
        with open(path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec) + '\n')
    except Exception as e:
        logger.warning('record_solve: could not append to %s: %s', path, e)


def prepare_input_features(zone_data, ml_type):
    """
    Prepare input features array for model prediction
    
    CRITICAL: Feature order must match training data!
    Training groups by FEATURE TYPE (all WWRs, then all shade_sizes, etc.),
    NOT by SIDE (all north, then all east, etc.)
    
    Args:
        zone_data: dict with zone parameters
        ml_type: string like "2_nw_0_1"
        
    Returns:
        list: ordered input features for the model
    """
    # Parse ml_type to determine which sides to include
    parts = ml_type.split("_")
    side_letters = parts[1] if len(parts) > 1 else ""
    
    # Base features (always included)
    features = [
        zone_data['width'],
        zone_data['length'],
        zone_data['height'],
        zone_data['rotation']
    ]
    
    # Helper to add features for all sides in order n, w, s, e
    def add_feature_type(feature_suffix):
        for side_letter in ['n', 'w', 's', 'e']:
            if side_letter in side_letters:
                side_name = {
                    'n': 'north',
                    'w': 'west',
                    's': 'south',
                    'e': 'east'
                }[side_letter]
                features.append(zone_data[f'{side_name}_{feature_suffix}'])
    
    # Add features grouped by TYPE (matching training data order)
    add_feature_type('wwr')         # Add all WWRs for active sides
    add_feature_type('shade_size')  # Add all shade_sizes for active sides
    add_feature_type('csr')         # Add all CSRs for active sides
    add_feature_type('sky_view')    # Add all sky_views for active sides (NEW)
    add_feature_type('adiabatic')   # Add all adiabatics for active sides
    
    return features


def m2dc_only(hb_model_json, shades_json, context_json, insulation, glazing_type):
    """
    Run only M2DC (Model to Data Conversion) without prediction
    Called from M2DC C# component
    
    Args:
        hb_model_json: Honeybee model as JSON string
        shades_json: List of Honeybee shades as JSON string
        context_json: List of context shades as JSON string
        insulation: float (0.02-0.06)
        glazing_type: int (0 or 1)
        
    Returns:
        List of zone data JSON strings (one per zone)
    """
    solve_id = os.environ.get('PREDICTA_SOLVE_ID', '-')
    input_hash = _hash_str(
        (hb_model_json or '') + '|' + (shades_json or '') + '|' + (context_json or '')
        + f'|{insulation}|{glazing_type}'
    )
    _trace('m2dc_only.begin', solve=solve_id, hash=input_hash)
    try:
        # Deserialize Honeybee objects from JSON
        print("[m2dc_only] Deserializing Honeybee model...")
        model_dict = json.loads(hb_model_json)
        hb_model = Model.from_dict(model_dict)
        
        # Deserialize shades
        shades = []
        if shades_json and shades_json != "[]":
            shades_list = json.loads(shades_json)
            for shade_dict in shades_list:
                shades.append(Shade.from_dict(shade_dict))
        
        # Deserialize context
        context = []
        if context_json and context_json != "[]":
            context_list = json.loads(context_json)
            for context_dict in context_list:
                context.append(Shade.from_dict(context_dict))
        
        print(f"[m2dc_only] Processing model with {len(hb_model.rooms)} rooms...")
        
        # Run M2DC to extract zone features
        zones_data = process_model(hb_model, shades, context, insulation, glazing_type)
        
        print(f"[m2dc_only] Extracted features for {len(zones_data)} zones")
        
        # Convert each zone dict to JSON string for better C# interop
        zones_json_list = [json.dumps(zone_data, indent=2) for zone_data in zones_data]
        
        print(f"[m2dc_only] Returning {len(zones_json_list)} JSON strings")
        _trace('m2dc_only.end', solve=solve_id, zones=len(zones_json_list))
        return zones_json_list
        
    except Exception as e:
        logger.exception('m2dc_only.failed solve=%s hash=%s', solve_id, input_hash)
        print(f"Error in m2dc_only: {e}")
        traceback.print_exc()
        raise


def predict_zone(zone_data, ml_type, models_dir):
    """
    Predict EUI and TA for a single zone
    Called from ML Prediction C# component
    
    Args:
        zone_data: dict with zone parameters
        ml_type: string model type identifier
        models_dir: path to models folder
        
    Returns:
        dict: {'eui': float, 'ta': float, 'area': float}
    """
    try:
        # Initialize ModelManager if needed
        manager = get_model_manager()
        if not manager.is_initialized():
            print("[predict_zone] Initializing ModelManager...")
            manager.initialize(models_dir)
            print(f"[predict_zone] ModelManager initialized with device: {manager.get_device()}")
        
        # Find model files
        eui_model_path = find_model_file(models_dir, ml_type, "EUI")
        ta_model_path = find_model_file(models_dir, ml_type, "TA")
        
        logger.debug(f"EUI model path: {eui_model_path}")
        logger.debug(f"TA model path: {ta_model_path}")
        
        eui_prediction = None
        ta_prediction = None
        
        if eui_model_path is None:
            logger.warning(f"No EUI model found for ml_type={ml_type}")
            eui_prediction = 0.0
        else:
            # Prepare input features
            input_features = prepare_input_features(zone_data, ml_type)
            model_filename = os.path.basename(eui_model_path)
            print(f"[predict_zone] EUI: model={model_filename[:50]}")
            print(f"[predict_zone] EUI: features({len(input_features)})={[round(f, 3) for f in input_features]}")
            
            # Predict EUI
            eui_prediction = manager.predict(eui_model_path, input_features)
            print(f"[predict_zone] EUI: prediction={eui_prediction:.2f}")
        
        if ta_model_path is None:
            logger.warning(f"No TA model found for ml_type={ml_type}")
            ta_prediction = 0.0
        else:
            # Prepare input features (same as EUI)
            input_features = prepare_input_features(zone_data, ml_type)
            
            # Predict TA
            ta_prediction = manager.predict(ta_model_path, input_features)
            print(f"[predict_zone] TA: prediction={ta_prediction:.2f}%")
        
        # Return result
        result = {
            'eui': eui_prediction if eui_prediction is not None else 0.0,
            'ta': ta_prediction if ta_prediction is not None else 0.0,
            'area': zone_data['area']
        }
        
        return result
        
    except Exception as e:
        print(f"Error in predict_zone: {e}")
        import traceback
        traceback.print_exc()
        raise


def get_ml_type_from_zone_json(zone_data_json):
    """
    Get ML type from zone data JSON string
    Called from Model Selector C# component
    
    Args:
        zone_data_json: JSON string with zone data
        
    Returns:
        string: ML type identifier (e.g., "2_nw_0_1")
    """
    solve_id = os.environ.get('PREDICTA_SOLVE_ID', '-')
    in_hash = _hash_str(zone_data_json)
    _trace('select.begin', solve=solve_id, hash=in_hash)
    try:
        zone_data = json.loads(zone_data_json)
        ml_type = get_ml_type_from_zone_data(zone_data)
        _trace('select.end', solve=solve_id, hash=in_hash, ml_type=ml_type)
        return ml_type
    except Exception as e:
        logger.exception('select.failed solve=%s hash=%s', solve_id, in_hash)
        print(f"Error in get_ml_type_from_zone_json: {e}")
        traceback.print_exc()
        raise


def predict_zone_json(zone_data_json, ml_type, models_dir):
    """
    Predict EUI and TA for a single zone from JSON string
    Called from ML Prediction C# component
    
    Args:
        zone_data_json: JSON string with zone parameters
        ml_type: string model type identifier
        models_dir: path to models folder
        
    Returns:
        dict: {'eui': float, 'ta': float, 'area': float}
    """
    solve_id = os.environ.get('PREDICTA_SOLVE_ID', '-')
    in_hash = _hash_str((zone_data_json or '') + '|' + (ml_type or ''))
    _trace('predict.begin', solve=solve_id, ml_type=ml_type, hash=in_hash)
    try:
        # Parse JSON string to dict
        zone_data = json.loads(zone_data_json)
        
        # Call existing predict_zone function
        result = predict_zone(zone_data, ml_type, models_dir)
        _trace('predict.end', solve=solve_id, ml_type=ml_type,
               eui=f"{result['eui']:.4f}", ta=f"{result['ta']:.4f}",
               area=f"{result['area']:.4f}")
        return result
        
    except Exception as e:
        logger.exception('predict.failed solve=%s ml_type=%s hash=%s', solve_id, ml_type, in_hash)
        print(f"Error in predict_zone_json: {e}")
        traceback.print_exc()
        raise


def test_backend():
    """
    Test function to verify backend works
    """
    print("Testing Predicta Backend...")
    print(f"Device: {get_model_manager().get_device() if get_model_manager().is_initialized() else 'Not initialized'}")
    
    # Test model selector
    try:
        from .model_selector import determine_ml_type
    except ImportError:
        from model_selector import determine_ml_type
    
    ml_type = determine_ml_type(0, 0, 1, 1, 0.04, 1)
    print(f"Test ml_type: {ml_type}")
    
    print("Backend test complete!")


if __name__ == "__main__":
    test_backend()

