from model_gen_function_EUI_TA import generate_model_from_csv
from model_simulation_function import total_load_calculation, comfort_calculation

def batch_simulation(cur_inputs, cons_set_lib, const_lib, mats_lib, residential_program, residential_schedules_lib, rows, path_to_epw, energyplus_path, simulation_folder, cop):
    batch_results = []
    for row in rows:
        inputs, eui_model, ta_model = generate_model_from_csv(cur_inputs, cons_set_lib, const_lib, mats_lib, residential_program, residential_schedules_lib, row)
        try:
            identifier, eui_result = total_load_calculation(eui_model, path_to_epw, energyplus_path, simulation_folder, cop)
        except:
            identifier, eui_result = eui_model.identifier, [-999, -999]
        try:
            identifier, ta_result = comfort_calculation(ta_model, path_to_epw, energyplus_path, simulation_folder)
        except:
            identifier, ta_result = ta_model.identifier, [-999, -999, -999]
        result = inputs + [round(load,4) for load in eui_result] + [round(pct,4) for pct in ta_result]
        batch_results.append(result)
    return batch_results