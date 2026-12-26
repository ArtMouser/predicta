import os
from trainTestFunction import trainANN, testANN, trainXGBoost, testXGBoost
from saveLoadModel import modelInfo
import matplotlib.pyplot as plt

def main():
    normalize = True    # Set to True to enable normalization, False to disable

    #trainGroupSides = ["nwes"]
    #trainGroupSides = ["nes", "nwe", "nws", "wes"]
    trainGroupSides = ["ens"]
    #trainGroupSides = ["es", "ne", "ns", "nw", "we", "ws"]
    #trainGroupSides = ["n"]
    #trainGroupSides = ["n", "w", "s", "e"]
    #trainGroupSides = ["n"]
    #trainGroupSides = ["0"]
    dataFolder = 'Data/'
    modelsFolder = 'savedModels/'
    plotResult = True

    #structureCollection = ["i-0_g-0","i-0_g-1","i-0.025_g-0","i-0.025_g-1","i-0.05_g-0","i-0.05_g-1"]
    #structureCollection = ["i-0_g-0","i-0_g-1","i-0.025_g-0","i-0.025_g-1","i-0.05_g-0"]
    #structureCollection = ["i-0_g-1","i-0.025_g-1","i-0.05_g-1"]
    structureCollection = ["i-0.025_g-0"]

    # Define your control flags
    predict_eui = True  # Set to False to predict TA (pct_neutral)
    use_shade_size_and_csr = True
    use_sky_exposure = False
    use_sky_view = True

    for group in trainGroupSides:
        for struct in structureCollection:
            testFilePath = f'{dataFolder}ts_{len(group) if group != "0" else "0"}_{group}_{struct}.csv'

            trainedModelPath = modelsFolder + "010_028__1.9715max_0.1153mae.pth"

            max_error, mae, mape, r2 = testANN(trainedModelPath, testFilePath, plotResult, predict_eui, use_shade_size_and_csr, use_sky_exposure, use_sky_view, normalize)
            
            max_error_formatted = "{:.4f}".format(max_error)
            mae_formatted = "{:.4f}".format(mae)
            mape_formatted = "{:.4f}".format(mape)
            r2_formatted = "{:.4f}".format(r2)


if __name__ == "__main__":
    main()