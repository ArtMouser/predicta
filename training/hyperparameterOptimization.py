import math
import os
import random
import numpy as np
import pandas as pd
from deap import base, creator, tools, algorithms
from trainTestFunction import trainANN, testANN, trainXGBoost, testXGBoost
from saveLoadModel import modelInfo

import multiprocessing
import itertools
import torch

model_type = 'ANN'  # Options: 'ANN', 'XGBoost'
normalize = True    # Set to True to enable normalization, False to disable

if model_type == 'ANN':
    max_layers = 6
    if normalize:
        optimizers_list = ['SGD', 'NAG', 'Adam', 'AdamW', 'RMSprop']
        activation_functions_list = ['Tanh', 'Softsign', 'ReLU', 'LeakyReLU', 'ELU', 'SELU']
    else:
        optimizers_list = ['Adam', 'RMSprop', 'Adagrad']
        activation_functions_list = ['ReLU', 'LeakyReLU', 'PReLU', 'ELU', 'SELU']
    param_ranges = {
        'num_layers': (1, max_layers),
        'hidden_layer_size_1': (30, 250),
        'hidden_layer_size_2': (30, 250),
        'hidden_layer_size_3': (30, 250),
        'hidden_layer_size_4': (30, 250),
        'hidden_layer_size_5': (30, 250),
        'hidden_layer_size_6': (30, 250),
        'learningRate': (0.0001, 0.1),
        'numEpochs': (50, 2000),
        'schedulerStepSize': (1, 50),
        'schedulerGamma': (0.1, 0.999),
        'schedulerLength': (50, 2000),
        'batchSize': (1000, 10000),
        'optimizer_type': (0, len(optimizers_list) - 1),
        'activation_function': (0, len(activation_functions_list) - 1),
    }
elif model_type == 'XGBoost':
    param_ranges = {
        'max_depth': (2, 20),
        'eta': (0.001, 0.3),
        'n_estimators': (50, 1000),
        'subsample': (0.5, 1.0),
        'colsample_bytree': (0.5, 1.0),
        'gamma': (0, 5),
        'min_child_weight': (1, 10),
        'reg_alpha': (0, 1),  # L1 regularization
        'reg_lambda': (0, 1),  # L2 regularization
        'early_stopping_rounds': (10, 100),
        'final_eta_ratio': (0.0001, 1)  # For learning rate scheduler (final_eta = eta * final_eta_ratio)
    }
else:
    raise ValueError(f"Unknown model type: {model_type}")

populationSize = 80
ngen = 100            # Number of Generations
cxpb = 0.7           # Crossover Probability
mutpb = 0.1          # Mutation Probability
eta = 1.0            # Distribution Index for Mutation
indpb = 0.1          # Independent Probability for Mutation of Each Attribute
alpha = 0.5          # Blend Crossover Alpha

dataFolder = './Data/'
csvOutputFolder = './hyperparameterOptimization/TA/'
trainGroupSide = "ensw"
structure = "i-0.025_g-0"

predict_eui = False
use_shade_size_and_csr = True
use_sky_exposure = False
use_sky_view = True

# Number of processes to use
num_gpus = torch.cuda.device_count()
print(f"Number of GPUs available: {num_gpus}")
processes_per_gpu = 5
num_processes = num_gpus * processes_per_gpu

# Generate the csv_output name
prediction_type = "EUI" if predict_eui else "TA"
features_used = f"{'sscsr' if use_shade_size_and_csr else ''}{'se' if use_sky_exposure else ''}{'sv' if use_sky_view else ''}"
i_value = structure.split('i-')[1].split('_')[0].replace('.', '')
g_value = structure.split('g-')[1]
csv_output = f'{csvOutputFolder}{len(trainGroupSide) if trainGroupSide != "0" else "0"}_{trainGroupSide}_{model_type}_{i_value}_{g_value}_{prediction_type}_{features_used}.csv'
models_folder = os.path.splitext(csv_output)[0]

# Initialize the toolbox at the global level
toolbox = base.Toolbox()


def main():

    # Initialize the multiprocessing pool
    pool = multiprocessing.Pool(processes=num_processes)
    
    # Register the pool's map function with DEAP
    toolbox.register("map", pool.map)

    if not os.path.exists(models_folder):
        os.makedirs(models_folder)

    trainFilePath = f'{dataFolder}ds_{len(trainGroupSide) if trainGroupSide != "0" else "0"}_{trainGroupSide}_{structure}.csv'
    testFilePath = f'{dataFolder}ts_{len(trainGroupSide) if trainGroupSide != "0" else "0"}_{trainGroupSide}_{structure}.csv'

    optimize(trainFilePath, testFilePath, predict_eui, use_shade_size_and_csr, use_sky_exposure, use_sky_view, csv_output)

    pool.close()
    pool.join()

def setup_deap():
    creator.create("FitnessMulti", base.Fitness, weights=(-1.0, -1.0))  # Three objectives: mae, max_error, numEpochs
    creator.create("Individual", list, fitness=creator.FitnessMulti)

    if model_type == 'ANN':
        toolbox.register("attr_num_layers", random.randint, param_ranges['num_layers'][0], param_ranges['num_layers'][1])
        for i in range(1, max_layers + 1):
            toolbox.register(f"attr_hidden_layer_size_{i}", random.randint, param_ranges[f'hidden_layer_size_{i}'][0], param_ranges[f'hidden_layer_size_{i}'][1])
        toolbox.register("attr_learningRate", random.uniform, param_ranges['learningRate'][0], param_ranges['learningRate'][1])
        toolbox.register("attr_numEpochs", random.randint, param_ranges['numEpochs'][0], param_ranges['numEpochs'][1])
        toolbox.register("attr_schedulerStepSize", random.randint, param_ranges['schedulerStepSize'][0], param_ranges['schedulerStepSize'][1])
        toolbox.register("attr_schedulerGamma", random.uniform, param_ranges['schedulerGamma'][0], param_ranges['schedulerGamma'][1])
        toolbox.register("attr_schedulerLength", random.randint, param_ranges['schedulerLength'][0], param_ranges['schedulerLength'][1])
        toolbox.register("attr_batchSize", random.randint, param_ranges['batchSize'][0], param_ranges['batchSize'][1])
        toolbox.register("attr_optimizer_type", random.randint, param_ranges['optimizer_type'][0], param_ranges['optimizer_type'][1])
        toolbox.register("attr_activation_function", random.randint, param_ranges['activation_function'][0], param_ranges['activation_function'][1])
        attr_functions = [toolbox.attr_num_layers]
        for i in range(1, max_layers + 1):
            attr_functions.append(getattr(toolbox, f"attr_hidden_layer_size_{i}"))
        attr_functions += [
            toolbox.attr_learningRate,
            toolbox.attr_numEpochs,
            toolbox.attr_schedulerStepSize,
            toolbox.attr_schedulerGamma,
            toolbox.attr_schedulerLength,
            toolbox.attr_batchSize,
            toolbox.attr_optimizer_type,
            toolbox.attr_activation_function
        ]
        low = [param_ranges['num_layers'][0]] + [param_ranges[f'hidden_layer_size_{i}'][0] for i in range(1, max_layers + 1)] + [
            param_ranges['learningRate'][0],
            param_ranges['numEpochs'][0],
            param_ranges['schedulerStepSize'][0],
            param_ranges['schedulerGamma'][0],
            param_ranges['schedulerLength'][0],
            param_ranges['batchSize'][0],
            param_ranges['optimizer_type'][0],
            param_ranges['activation_function'][0]
        ]
        up = [param_ranges['num_layers'][1]] + [param_ranges[f'hidden_layer_size_{i}'][1] for i in range(1, max_layers + 1)] + [
            param_ranges['learningRate'][1],
            param_ranges['numEpochs'][1],
            param_ranges['schedulerStepSize'][1],
            param_ranges['schedulerGamma'][1],
            param_ranges['schedulerLength'][1],
            param_ranges['batchSize'][1],
            param_ranges['optimizer_type'][1],
            param_ranges['activation_function'][1]
        ]
    elif model_type == 'XGBoost':
        # Attributes for XGBoost
        toolbox.register("attr_max_depth", random.randint, *param_ranges['max_depth'])
        toolbox.register("attr_eta", random.uniform, *param_ranges['eta'])
        toolbox.register("attr_n_estimators", random.randint, *param_ranges['n_estimators'])
        toolbox.register("attr_subsample", random.uniform, *param_ranges['subsample'])
        toolbox.register("attr_colsample_bytree", random.uniform, *param_ranges['colsample_bytree'])
        toolbox.register("attr_gamma", random.uniform, *param_ranges['gamma'])
        toolbox.register("attr_min_child_weight", random.uniform, *param_ranges['min_child_weight'])
        toolbox.register("attr_reg_alpha", random.uniform, *param_ranges['reg_alpha'])
        toolbox.register("attr_reg_lambda", random.uniform, *param_ranges['reg_lambda'])
        toolbox.register("attr_early_stopping_rounds", random.randint, *param_ranges['early_stopping_rounds'])
        toolbox.register("attr_final_eta_ratio", random.uniform, *param_ranges['final_eta_ratio'])

        attr_functions = (
            toolbox.attr_max_depth,
            toolbox.attr_eta,
            toolbox.attr_n_estimators,
            toolbox.attr_subsample,
            toolbox.attr_colsample_bytree,
            toolbox.attr_gamma,
            toolbox.attr_min_child_weight,
            toolbox.attr_reg_alpha,
            toolbox.attr_reg_lambda,
            toolbox.attr_early_stopping_rounds,
            toolbox.attr_final_eta_ratio
        )

        param_keys = list(param_ranges.keys())
        low = [param_ranges[key][0] for key in param_keys]
        up = [param_ranges[key][1] for key in param_keys]
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    toolbox.register("individual", tools.initCycle, creator.Individual, attr_functions, n=1)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("mate", tools.cxBlend, alpha=alpha)
    toolbox.register("mutate", tools.mutPolynomialBounded, low=low, up=up, eta=eta, indpb=indpb)
    toolbox.register("select", tools.selNSGA2)
    return toolbox

def load_last_generation(csv_output, hyperparameter_names):
    try:
        df = pd.read_csv(csv_output)
        required_columns = ['gen', 'instance'] + hyperparameter_names + ['mae', 'max_error', 'mape', 'r2']
        if not all(col in df.columns for col in required_columns):
            print(f"CSV file {csv_output} has an incorrect structure.")
            return None, None
        last_gen = df['gen'].max()
        if pd.isna(last_gen):
            return None, None
        else:
            print(f"Resuming from generation {int(last_gen)+1}")
            last_population = df[df['gen'] == last_gen]
            population = []
            for _, row in last_population.iterrows():
                ind = creator.Individual(row[hyperparameter_names].values.tolist())
                ind.fitness.values = (row['mae'], row['max_error'])
                ind.mape = row['mape']
                ind.r2 = row['r2']
                population.append(ind)
            return df, int(last_gen) + 1
    except FileNotFoundError:
        return None, None

def optimize(trainFilePath, testFilePath, predict_eui, use_shade_size_and_csr, use_sky_exposure, use_sky_view, csv_output):
    toolbox = setup_deap()

    if model_type == 'ANN':
        hyperparameter_names = ['num_layers'] + [f'hidden_layer_size_{i}' for i in range(1, max_layers + 1)] + [
            'learningRate', 'numEpochs', 'schedulerStepSize', 'schedulerGamma', 'schedulerLength', 'batchSize',
            'optimizer_type', 'activation_function'
        ]
    elif model_type == 'XGBoost':
        hyperparameter_names = [
            'max_depth', 'eta', 'n_estimators', 'subsample',
            'colsample_bytree', 'gamma', 'min_child_weight',
            'reg_alpha', 'reg_lambda', 'early_stopping_rounds', 'final_eta_ratio'
        ]
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    logbook = tools.Logbook()
    logbook.header = ['gen', 'instance'] + hyperparameter_names + ['mae', 'max_error', 'mape', 'r2']

    # Load the last generation if possible
    df, start_gen = load_last_generation(csv_output, hyperparameter_names)
    if start_gen is None:
        start_gen = 1
        population = toolbox.population(n=populationSize)
    else:
        # Load the population from the last generation
        last_population = df[df['gen'] == start_gen - 1]
        population = []
        for _, row in last_population.iterrows():
            ind = creator.Individual(row[hyperparameter_names].values.tolist())
            ind.fitness.values = (row['mae'], row['max_error'])
            population.append(ind)
        print(f"Population loaded from generation {start_gen-1}")


    if start_gen == 1:
        gpu_ids = [i % num_gpus for i in range(len(population))]
        args = [(ind, gpu_ids[i], trainFilePath, testFilePath, predict_eui, use_shade_size_and_csr, use_sky_exposure, use_sky_view, normalize, 0, population.index(ind)) for i, ind in enumerate(population)]
        fits = toolbox.map(evaluate, args)
        for fit, ind in zip(fits, population):
            mae, max_error, mape, r2 = fit
            ind.fitness.values = (mae, max_error)  # Assign only the first two values
            ind.mape = mape  # Store MAPE as an attribute
            ind.r2 = r2      # Store Rsq as an attribute
            print(f"Assigned fitness: {ind.fitness.values}")

    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean, axis=0)
    stats.register("std", np.std, axis=0)
    stats.register("min", np.min, axis=0)
    stats.register("max", np.max, axis=0)

    all_results = []

    for gen in range(start_gen, ngen + 1):
        offspring = algorithms.varAnd(population, toolbox, cxpb, mutpb)

        for ind in offspring:
            # Ensure hyperparameters stay within bounds
            ind[:] = [max(min(param, param_ranges[key][1]), param_ranges[key][0]) for param, key in zip(ind, param_ranges.keys())]
            # Cast to appropriate types
            ind[:] = [int(param) if isinstance(param_ranges[key][0], int) else float(param) for param, key in zip(ind, param_ranges.keys())]

        gpu_ids = [i % num_gpus for i in range(len(offspring))]
        
        args = [(ind, gpu_ids[i], trainFilePath, testFilePath, predict_eui, use_shade_size_and_csr, use_sky_exposure, use_sky_view, normalize, gen, offspring.index(ind)) for i, ind in enumerate(offspring)]
        fits = toolbox.map(evaluate, args)
        for fit, ind in zip(fits, offspring):
            mae, max_error, mape, r2 = fit
            ind.fitness.values = (mae, max_error)  # Assign only MAE and max_error
            ind.mape = mape  # Store MAPE as an attribute
            ind.r2 = r2      # Store Rsq as an attribute
            print(f"Assigned fitness: {ind.fitness.values}")

        for ind in population + offspring:
            if not isinstance(ind.fitness.values, tuple) or len(ind.fitness.values) != 2:
                raise ValueError(f"Invalid fitness values in population or offspring: {ind.fitness.values}")

        population = toolbox.select(offspring + population, k=len(population))

        record = stats.compile(population)
        logbook.record(gen=gen, nevals=len(population), **{k: str(v) for k, v in record.items()})
        print(logbook.stream)

        # Save generation results
        for idx, ind in enumerate(population):
            mae, max_error = ind.fitness.values
            mape = getattr(ind, 'mape', None)
            r2 = getattr(ind, 'r2', None)
            all_results.append([
                gen,
                idx,
                *ind,
                mae,
                max_error,
                mape,
                r2
            ])

        # Write results of the current generation to the CSV
        df_gen = pd.DataFrame(all_results, columns=logbook.header)
        df_gen.replace([np.inf, -np.inf], np.nan, inplace=True)
        df_gen.dropna(subset=['mae', 'max_error'], inplace=True)
        # For the first generation, write header; for subsequent generations, append without header
        df_gen.to_csv(csv_output, mode='a', header=(gen == start_gen), index=False)
        all_results.clear()

    return population

def evaluate(args):
    (individual, gpu_id, trainFilePath, testFilePath, predict_eui, use_shade_size_and_csr, use_sky_exposure, use_sky_view, normalize, gen, instance) = args
    # Set the GPU device
    #device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    #torch.cuda.set_device(device)

    # Set the GPU device
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)
        device = torch.device(f"cuda:{gpu_id}")
    else:
        device = torch.device("cpu")

    if model_type == 'ANN':
        num_layers = int(individual[0])
        hidden_layer_sizes = [int(individual[i]) for i in range(1, max_layers + 1)]
        hidden_layer_sizes = hidden_layer_sizes[:num_layers]
        other_params_start_index = max_layers + 1
        learningRate = individual[other_params_start_index]
        numEpochs = individual[other_params_start_index + 1]
        schedulerStepSize = individual[other_params_start_index + 2]
        schedulerGamma = individual[other_params_start_index + 3]
        schedulerLength = individual[other_params_start_index + 4]
        batchSize = individual[other_params_start_index + 5]
        optimizer_type_idx = int(individual[other_params_start_index + 6])
        activation_function_idx = int(individual[other_params_start_index + 7])

        optimizer_type = optimizers_list[optimizer_type_idx]
        activation_function = activation_functions_list[activation_function_idx]

        print(f"Optimizer Type Index: {optimizer_type_idx}, Optimizer: {optimizer_type}")
        print(f"Activation Function Index: {activation_function_idx}, Activation Function: {activation_function}")

        params = {
                    'hidden_layer_sizes': hidden_layer_sizes,
                    'learningRate': learningRate,
                    'numEpochs': int(numEpochs),
                    'schedulerStepSize': int(schedulerStepSize),
                    'schedulerGamma': schedulerGamma,
                    'schedulerLength': int(schedulerLength),
                    'batchSize': int(batchSize),
                    'shuffle': True,
                    'optimizer_type': optimizer_type,
                    'activation_function': activation_function,
                }
        trainedModelPath = os.path.join(models_folder, f"{gen}_{instance}.pth")
        try:
            trainANN(trainFilePath, trainedModelPath, params, predict_eui, use_shade_size_and_csr, use_sky_exposure, use_sky_view, normalize)
            # input_size, hidden_layer_sizes_loaded, output_size, activation_function_loaded, normalization_params_loaded = modelInfo(trainedModelPath)
            # numLayers = len(hidden_layer_sizes_loaded)
            max_error, mae, mape, r2 = testANN(trainedModelPath, testFilePath, False, predict_eui, use_shade_size_and_csr, use_sky_exposure, use_sky_view, normalize)
            if any(math.isnan(metric) or math.isinf(metric) for metric in [mae, max_error, mape, r2]):
                print(f"Invalid fitness values for individual {individual}, setting fitness to infinity.")
                mae, max_error, mape, r2 = float('inf'), float('inf'), float('inf'), float('-inf')
            # Rename model file to include max and mae
            new_model_name = f"{gen:03d}_{instance:03d}__{max_error:.4f}max_{mae:.4f}mae.pth"
            os.rename(trainedModelPath, os.path.join(models_folder, new_model_name))
            print(f"Evaluating individual: {individual}")
            print(f"mae: {mae}, max_error: {max_error}, mape: {mape}, r2: {r2}")
            return mae, max_error, mape, r2
        except Exception as e:
            print(f"Error evaluating individual {individual}: {e}")
            return float('inf'), float('inf'), float('inf'), float('-inf')
    elif model_type == 'XGBoost':
        # Unpack individual
        (max_depth, eta, n_estimators, subsample, colsample_bytree, gamma,
        min_child_weight, reg_alpha, reg_lambda, early_stopping_rounds, final_eta_ratio) = individual

        trainedModelPath = os.path.join(models_folder, f"{gen}_{instance}.json")
        try:
            params = {
                'max_depth': int(max_depth),
                'eta': eta,
                'subsample': subsample,
                'colsample_bytree': colsample_bytree,
                'gamma': gamma,
                'min_child_weight': min_child_weight,
                'reg_alpha': reg_alpha,
                'reg_lambda': reg_lambda,
                'objective': 'reg:squarederror',
                'eval_metric': 'mae',
                'final_eta_ratio': final_eta_ratio  # Include in params for scheduler
            }
            num_boost_round = int(n_estimators)
            early_stopping_rounds = int(early_stopping_rounds)
            trainXGBoost(trainFilePath, trainedModelPath, params, num_boost_round, early_stopping_rounds,
                        predict_eui, use_shade_size_and_csr, use_sky_exposure, use_sky_view, normalize)
            max_error, mae, mape, r2 = testXGBoost(trainedModelPath, testFilePath, False, predict_eui,
                                        use_shade_size_and_csr, use_sky_exposure, use_sky_view, normalize)
            new_model_name = f"{gen}_{instance}__{max_error:.4f}max_{mae:.4f}mae.json"

            # Ensure unique filename
            destination_path = os.path.join(models_folder, new_model_name)
            if os.path.exists(destination_path):
                # Append a unique identifier
                unique_new_model_name = get_unique_filename(models_folder, new_model_name)
                destination_path = os.path.join(models_folder, unique_new_model_name)
            os.rename(trainedModelPath, destination_path)

            print(f"Evaluating individual: {individual}")
            print(f"mae: {mae}, max_error: {max_error}, mape: {mape}, r2: {r2}")
            return mae, max_error, mape, r2
        except Exception as e:
            print(f"Error evaluating individual {individual}: {e}")
            return float('inf'), float('inf'), float('inf'), float('-inf')
    else:
        raise ValueError(f"Unknown model type: {model_type}")

def get_unique_filename(directory, filename):
    base, extension = os.path.splitext(filename)
    counter = 1
    new_filename = filename
    while os.path.exists(os.path.join(directory, new_filename)):
        new_filename = f"{base}_{counter}{extension}"
        counter += 1
    return new_filename

if __name__ == "__main__":
    multiprocessing.set_start_method('spawn')
    main()