import sys
from os.path import dirname
sys.path.append("EP-Simulations-EUI-TA/.venv/lib/python3.10/site-packages/")

from multiprocessing import Pool
import math
import csv
import time
import subprocess
import json

from batch_simulation_function import batch_simulation

if __name__ == '__main__':

    # SETTINGS
    start_row = 2             # first row in csv file with input parameters for simulation
    end_row = 0               # last row in csv file with input parameters for simulation
    rows_in_batch = 10        # number of models to be sent to each worker at a time
    nb_process = 125          # number of workers
    chunk_size = 10000        # number of simulations to be written to output csv file at a time (Data loss prevention)

    # PATHS
    path_for_csv_inputs = 'EP-Simulations-EUI-TA/resources/input_sets_upd_nov25/ds_1_e_i-0.05_g-0.csv'
    path_for_csv_outputs = 'EP-Simulations-EUI-TA/outputs_upd_nov25/100_000_ds_1_e_i-0.05_g-0.csv'
    path_to_epw = 'EP-Simulations-EUI-TA/resources/ISR_Tel.Aviv-Bet.Dagan.401790_MSI/ISR_Tel.Aviv-Bet.Dagan.401790_MSI.epw'
    energyplus_path = None #'/usr/local/EnergyPlus-23-2-0'    # None = C:\EnergyPlusV**-*-*
    simulation_folder = "EP-Simulations-EUI-TA/simulation"
    cop = 3
    with open(path_for_csv_inputs) as f:
        csv_length = sum(1 for line in f)
    if end_row < start_row:
        end_row = csv_length
        

    # Upload inputs from csv file
    inputs_csv = open(path_for_csv_inputs)
    inputs_lib = csv.DictReader(inputs_csv)

    # Upload resources (construction set, constructions, materials, program and schedules)
    #cons_set_json = open('Cross-Project-BP-Prediction/resources/standards/IS_5280_ConstSets.json')
    #const_json = open('Cross-Project-BP-Prediction/resources/standards/IS_5280_Constr.json')
    #mats_json = open('Cross-Project-BP-Prediction/resources/standards/IS_5280_Mats.json')
    #residential_program_json = open('Cross-Project-BP-Prediction/resources/standards/IS_5280_Program.json')
    #residential_schedules_json = open('Cross-Project-BP-Prediction/resources/standards/IS_5280_Schedules.json')

    cons_set_json = open('EP-Simulations-EUI-TA/resources/standards/IS_5280_ConstSets.json')
    const_json = open('EP-Simulations-EUI-TA/resources/standards/IS_5280_Constr.json')
    mats_json = open('EP-Simulations-EUI-TA/resources/standards/IS_5280_Mats.json')
    residential_program_json = open('EP-Simulations-EUI-TA/resources/standards/IS_5280_Program.json')
    residential_schedules_json = open('EP-Simulations-EUI-TA/resources/standards/IS_5280_Schedules.json')
    
    cons_set_lib = json.load(cons_set_json)
    const_lib = json.load(const_json)
    mats_lib = json.load(mats_json)
    residential_program = json.load(residential_program_json)
    residential_schedules_lib = json.load(residential_schedules_json)
    
    cons_set_json.close()
    const_json.close()
    mats_json.close()
    residential_program_json.close()
    residential_schedules_json.close()
    

    # WRITE HEADERS
    headers = ["width", "length", "height", "rotation",
           "north_wwr", "west_wwr", "south_wwr", "east_wwr",
           "north_shade_size", "west_shade_size", "south_shade_size", "east_shade_size",
           "north_csr", "west_csr", "south_csr", "east_csr",
           "north_sky_exposure", "west_sky_exposure", "south_sky_exposure", "east_sky_exposure",
           "north_sky_view", "west_sky_view", "south_sky_view", "east_sky_view",
           "north_adiabatic", "west_adiabatic", "south_adiabatic", "east_adiabatic",
           "insulation", "glazing_type",
           "cooling", "heating",
           "pct_hot", "pct_neutral", "pct_cold"]
    results_csv = open(path_for_csv_outputs, "a", newline='')
    writer = csv.writer(results_csv)
    writer.writerow(headers)

    # Create groups of ranges representing input CSV row numbers spited in batches and chunks
    ranges = []
    for i in range(math.floor((end_row-start_row)/rows_in_batch)):
        ranges.append(range(i * rows_in_batch + start_row, (i + 1) * rows_in_batch + start_row))
    ranges.append(range(math.floor((end_row-start_row)/rows_in_batch) * rows_in_batch + start_row, end_row + 1))
    ranges = [ranges[i:i+math.floor(chunk_size/rows_in_batch)] for i in range(0, len(ranges), math.floor(chunk_size/rows_in_batch))]

    t = time.time()
    error_count = 0
    for range in ranges:
        cur_inputs = {}
        if inputs_lib.line_num == range[0].start:
            cur_inputs.update({str(inputs_lib.line_num) : row})
        for row in inputs_lib:
            if inputs_lib.line_num < range[0].start:
                continue
            if inputs_lib.line_num >= range[-1].stop:
                break
            cur_inputs.update({str(inputs_lib.line_num) : row})

        # Start Multiprocessing
        p = Pool(nb_process)
        batched_results = p.starmap(batch_simulation, [(cur_inputs, cons_set_lib, const_lib, mats_lib, residential_program, residential_schedules_lib, rows, path_to_epw, energyplus_path, simulation_folder, cop) for rows in range])
        p.close()
        p.join()

        # Flatten results
        results = []
        for batch in batched_results:
            for result in batch:
                if -999 in result:
                    error_count += 1
                else: results.append(result)

        for result in results:
            writer.writerow(result)

    inputs_csv.close()
    results_csv.close()
    t=time.time()-t
    print("Total time spent: " + str(t))
    print("Errors: " + str(error_count))