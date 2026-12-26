import time

import torch
import math
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
from torch.optim import lr_scheduler
import numpy as np
import matplotlib.pyplot as plt

from MultiLayerNN import MultiLayerNN
import xgboost as xgb
from dataloader import loadData, loadDataForXGBoost
from saveLoadModel import saveModel, loadModel, modelInfo


def trainANN(trainFilePath, trainedModelPath, params, predict_eui=True, use_shade_size_and_csr=True, use_sky_exposure=True, use_sky_view=True, normalize=False):
    device = params.get('device', torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")

    t = time.time()

    dataset = loadData(trainFilePath, device, predict_eui, use_shade_size_and_csr, use_sky_exposure, use_sky_view, normalize)
    if normalize:
        normalization_params = {
            'x_mean': dataset.x_mean,
            'x_std': dataset.x_std,
            'y_mean': dataset.y_mean,
            'y_std': dataset.y_std
        }
    else:
        normalization_params = None
    train_loader = DataLoader(dataset=dataset, batch_size=params['batchSize'], shuffle=params['shuffle'], num_workers=0)

    t_dataLoad = time.time() - t
    print("Dataset and trainingset load time: " + str(t_dataLoad))

    # convert to an iterator and look at one random sample
    dataiter = iter(train_loader)
    data = next(dataiter)
    features, labels = data


    # 0) Training samples, watch the shape!
    X = features
    Y = labels

    i_samples, i_features = X.shape
    o_samples, o_features = Y.shape

    # 1) Design Model, the model has to implement the forward pass!
    # Here we can use a built-in model from PyTorch
    input_size = i_features
    output_size = o_features

    print(f'Model input size: {input_size}, Model output size: {output_size}')
    model = MultiLayerNN(input_size, params['hidden_layer_sizes'], output_size, params['activation_function']).to(device)

    loss = nn.MSELoss()
    
    optimizer_type = params.get('optimizer_type', 'Adam')

    if optimizer_type == 'Adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=params['learningRate'])
    elif optimizer_type == 'RMSprop':
        optimizer = torch.optim.RMSprop(model.parameters(), lr=params['learningRate'])
    elif optimizer_type == 'Adagrad':
        optimizer = torch.optim.Adagrad(model.parameters(), lr=params['learningRate'])
    elif optimizer_type == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=params['learningRate'], momentum=0.9)
    elif optimizer_type == 'NAG':
        optimizer = torch.optim.SGD(model.parameters(), lr=params['learningRate'], momentum=0.9, nesterov=True)
    elif optimizer_type == 'AdamW':
        optimizer = torch.optim.AdamW(model.parameters(), lr=params['learningRate'])
    else:
        raise ValueError(f"Unknown optimizer type: {optimizer_type}")

    step_lr_scheduler = lr_scheduler.StepLR(optimizer, step_size=params['schedulerStepSize'], gamma=params['schedulerGamma'])

    # 3) Training loop
    for epoch in range(params['numEpochs']):
        for i, (inputs, labels) in enumerate(train_loader):
            # predict = forward pass with our model
            y_predicted = model(inputs)

            # loss
            l = loss(labels, y_predicted)

            if torch.isnan(l):
                print("Loss is NaN, stopping training.")
                raise ValueError("Loss became NaN during training.")

            # calculate gradients = backward pass
            l.backward()

            # update weights
            optimizer.step()

            # zero the gradients after updating
            optimizer.zero_grad()

            if (epoch % 10 == 0 and i == 0) or (epoch + 1 == params['numEpochs'] and i == 0):
                print('epoch', epoch+1,  ' loss =', l.item())

        if epoch < params['schedulerLength']:
            step_lr_scheduler.step()

    saveModel(model, trainedModelPath, input_size, params['hidden_layer_sizes'], output_size, params['numEpochs'], params['activation_function'], normalization_params)

    t_train = time.time() - t - t_dataLoad
    print("Model training time: " + str(t_train))


def testANN(modelPath, testFilePath, plotResult=False, predict_eui=True, use_shade_size_and_csr=True, use_sky_exposure=True, use_sky_view=True, normalize=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_size, hidden_layer_sizes, output_size, activation_function, normalization_params = modelInfo(modelPath)
    print(f"Input size: {input_size}, Hidden layer sizes: {hidden_layer_sizes}, Output size: {output_size}, Activation function: {activation_function}, Normalization params: {normalization_params}")
    testset = loadData(testFilePath, device, predict_eui, use_shade_size_and_csr, use_sky_exposure, use_sky_view, normalize, normalization_params)
    trainedModel = MultiLayerNN(input_size, hidden_layer_sizes, output_size, activation_function).to(device)
    epoch = loadModel(trainedModel, modelPath)

    with torch.no_grad():
        test_prediction = trainedModel(testset.x_data)
        test_true = testset.y_data

        # De-normalize predictions and true labels
        if normalize and normalization_params is not None:
            y_mean = normalization_params['y_mean'].to(device)
            y_std = normalization_params['y_std'].to(device)
            test_prediction = test_prediction * y_std + y_mean
            test_true = test_true * y_std + y_mean

        errors = torch.abs(test_true - test_prediction)

        # Check for NaNs in errors
        if torch.isnan(errors).any():
            print("NaN values detected in errors, setting max and acc to infinity.")
            return float('inf'), float('inf')

        max = errors.max().item()
        mae = torch.sum(torch.abs(test_true - test_prediction)).item() / testset.y_data.shape[0]

        # Compute MAPE
        epsilon = 1e-10  # Small value to prevent division by zero
        mape = torch.mean(torch.abs((test_true - test_prediction) / (test_true + epsilon))) * 100
        mape = mape.item()

        # Compute R2
        ss_res = torch.sum((test_true - test_prediction) ** 2)
        ss_tot = torch.sum((test_true - torch.mean(test_true)) ** 2)
        r2 = 1 - ss_res / (ss_tot + epsilon)  # Add epsilon to avoid division by zero
        r2 = r2.item()

        # Additional checks for NaN or infinite values
        if any(math.isnan(metric) or math.isinf(metric) for metric in [max, mae, mape, r2]):
            print("NaN or infinite values detected in testANN, setting metrics to infinity.")
            return float('inf'), float('inf'), float('inf'), float('-inf')

        print(test_prediction, test_true)
        print(f'Max Error: {max}, MAE: {mae}, MAPE: {mape}, Rsq: {r2}')

        if plotResult:
            plt.plot(test_true.cpu().numpy(), test_prediction.cpu().numpy(), 'ro')
            plt.xlabel('Actual Values')
            plt.ylabel('Predicted Values')
            plt.show()

        return max, mae, mape, r2


def trainXGBoost(trainFilePath, trainedModelPath, params, num_boost_round,
                 early_stopping_rounds, predict_eui, use_shade_size_and_csr,
                 use_sky_exposure, use_sky_view, normalize=False):
    # Load data
    data = loadDataForXGBoost(trainFilePath, predict_eui, use_shade_size_and_csr,
                              use_sky_exposure, use_sky_view, normalize)
    X_train, y_train = data['X'], data['y']
    dtrain = xgb.DMatrix(X_train, label=y_train)

    # Set the device and tree_method parameters
    if torch.cuda.is_available():
        params['tree_method'] = 'hist'  # Use 'hist' for both GPU and CPU
        params['device'] = 'cuda'       # Specify 'cuda' for GPU
    else:
        params['tree_method'] = 'hist'
        params['device'] = 'cpu'        # Specify 'cpu' for CPU

    # Get the final_eta_ratio from params
    final_eta_ratio = params.get('final_eta_ratio', 0.1)
    initial_eta = params['eta']
    final_eta = initial_eta * final_eta_ratio
    num_boost_round = int(num_boost_round)

    # Define learning rate scheduler
    def lr_scheduler(boosting_round, num_boost_round=num_boost_round):
        return initial_eta * ((final_eta / initial_eta) ** (boosting_round / num_boost_round))

    lr_callback = xgb.callback.LearningRateScheduler(lr_scheduler)

    # Train the model with the learning rate scheduler
    evals_result = {}
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round,
        early_stopping_rounds=early_stopping_rounds,
        callbacks=[lr_callback],
        evals=[(dtrain, 'train')],
        evals_result=evals_result
    )

    # Save the model
    model.save_model(trainedModelPath)

def testXGBoost(trainedModelPath, testFilePath, plotResult, predict_eui,
                use_shade_size_and_csr, use_sky_exposure, use_sky_view, normalize=False, normalization_params=None):
    # Load data
    data = loadDataForXGBoost(testFilePath, predict_eui, use_shade_size_and_csr,
                              use_sky_exposure, use_sky_view, normalize, normalization_params)
    X_test, y_test = data['X'], data['y']
    dtest = xgb.DMatrix(X_test, label=y_test)

    # Load model
    model = xgb.Booster()
    model.load_model(trainedModelPath)

    # Predict
    y_pred = model.predict(dtest)

    # De-normalize predictions and true labels
    if normalize and normalization_params is not None:
        y_mean = normalization_params['y_mean']
        y_std = normalization_params['y_std']
        y_pred = y_pred * y_std + y_mean
        y_test = y_test * y_std + y_mean

    # Calculate metrics
    mae = np.mean(np.abs(y_pred - y_test))
    max_error = np.max(np.abs(y_pred - y_test))

    # Compute MAPE
    epsilon = 1e-10
    mape = np.mean(np.abs((y_test - y_pred) / (y_test + epsilon))) * 100

    # Compute R2
    ss_res = np.sum((y_test - y_pred) ** 2)
    ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
    r2 = 1 - ss_res / (ss_tot + epsilon)

    # Check for NaN or infinite values
    if any(np.isnan(metric) or np.isinf(metric) for metric in [mae, max_error, mape, r2]):
        print("NaN or infinite values detected in testXGBoost, setting metrics to infinity.")
        return float('inf'), float('inf'), float('inf'), float('-inf')

    print(f'Max Error: {max_error}, MAE: {mae}, MAPE: {mape}, Rsq: {r2}')

    if plotResult:
        plt.figure()
        plt.scatter(y_test, y_pred, alpha=0.5)
        plt.xlabel('Actual')
        plt.ylabel('Predicted')
        plt.show()

    return max_error, mae, mape, r2