import os
from trainTestFunction import trainANN, testANN, trainXGBoost, testXGBoost
from saveLoadModel import modelInfo
import matplotlib.pyplot as plt

def main():
    normalize = True    # Set to True to enable normalization, False to disable

    #trainGroupSides = ["ensw"]
    #trainGroupSides = ["nes", "nwe", "nws", "wes"]
    #trainGroupSides = ["ens"]
    #trainGroupSides = ["ens", "enw", "esw", "nsw"]
    trainGroupSides = ["en", "es", "ew", "ns", "nw", "sw"]
    #trainGroupSides = ["n"]
    #trainGroupSides = ["n", "w", "s", "e"]
    #trainGroupSides = ["0"]
    dataFolder = 'Data/'
    modelsFolder = 'savedModels/'
    plotResult = False

    structureCollection = ["i-0_g-0","i-0_g-1","i-0.025_g-0","i-0.025_g-1","i-0.05_g-0","i-0.05_g-1"]
    #structureCollection = ["i-0_g-0","i-0_g-1","i-0.025_g-0","i-0.025_g-1","i-0.05_g-0"]
    #structureCollection = ["i-0_g-1","i-0.025_g-1","i-0.05_g-1"]
    #structureCollection = ["i-0.025_g-0"]

    # Define your control flags
    predict_eui = False  # Set to False to predict TA (pct_neutral)
    use_shade_size_and_csr = True
    use_sky_exposure = False
    use_sky_view = True

    for group in trainGroupSides:
        for struct in structureCollection:
            trainFilePath = f'{dataFolder}ds_{len(group) if group != "0" else "0"}_{group}_{struct}.csv'
            testFilePath = f'{dataFolder}ts_{len(group) if group != "0" else "0"}_{group}_{struct}.csv'

            print("Current trainFilePath: ", trainFilePath)
            print("Current testFilePath: ", testFilePath)

            trainedModelPath = modelsFolder + "temp.pth"
            params = {
                'hidden_layer_sizes': [95, 177, 96, 114, 113, 122],
                'learningRate': 0.0825894418587428,
                'numEpochs': 2000,
                'schedulerStepSize': 48,
                'schedulerGamma': 0.969644303278402,
                'schedulerLength': 249,
                'batchSize': 1000,
                'shuffle': True,
                'optimizer_type': 'SGD', # if Normalized: 'SGD', 'NAG', 'Adam', 'AdamW', 'RMSprop'; if not: 'Adam', 'RMSprop', 'Adagrad'
                'activation_function': 'Tanh', # if Normalized: 'Tanh', 'Softsign', 'ReLU', 'LeakyReLU', 'ELU', 'SELU'; if not: 'ReLU', 'LeakyReLU', 'PReLU', 'ELU', 'SELU'
            }
            trainANN(
                trainFilePath,
                trainedModelPath,
                params,
                predict_eui,
                use_shade_size_and_csr,
                use_sky_exposure,
                use_sky_view,
                normalize
            )
            input_size, hidden_layer_sizes_loaded, output_size, activation_function_loaded, normalization_params_loaded = modelInfo(trainedModelPath)
            numLayers = len(hidden_layer_sizes_loaded)
            max_error, mae, mape, r2 = testANN(trainedModelPath, testFilePath, plotResult, predict_eui, use_shade_size_and_csr, use_sky_exposure, use_sky_view, normalize)
            
            max_error_formatted = "{:.4f}".format(max_error)
            mae_formatted = "{:.4f}".format(mae)
            mape_formatted = "{:.4f}".format(mape)
            r2_formatted = "{:.4f}".format(r2)

            prediction_type = "EUI" if predict_eui else "TA"
            features_used = f"{'sscsr' if use_shade_size_and_csr else ''}{'se' if use_sky_exposure else ''}{'sv' if use_sky_view else ''}"
            
            i_value = struct.split('i-')[1].split('_')[0].replace('.', '')
            g_value = struct.split('g-')[1]

            model_extension = '.pth'
            model_params = f'{len(params["hidden_layer_sizes"])}x{"_".join(map(str, params["hidden_layer_sizes"]))}'

            modelName = f'{modelsFolder}ANN_{len(group) if group != "0" else "0"}_{group}_{i_value}_{g_value}_{max_error_formatted}max_{mae_formatted}mae_{mape_formatted}mape_{r2_formatted}r2_{model_params}_{prediction_type}_{features_used}{model_extension}'
            os.rename(trainedModelPath, modelName)


if __name__ == "__main__":
    main()