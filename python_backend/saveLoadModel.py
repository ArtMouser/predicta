import torch

def saveModel(model, path, inputSize, hidden_layer_sizes, outputSize, epoch, activation_function, normalization_params=None):
    checkpoint = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "input_size": inputSize,
            "output_size": outputSize,
            "hidden_layer_sizes": hidden_layer_sizes,
            "activation_function": activation_function,
            "normalization_params": normalization_params,
            }
    torch.save(checkpoint, path)

def loadModel(model, path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state'])
    epoch = checkpoint['epoch']
    model.eval()
    return epoch

def modelInfo(path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    return (
        checkpoint["input_size"],
        checkpoint["hidden_layer_sizes"],
        checkpoint["output_size"],
        checkpoint["activation_function"],
        checkpoint.get("normalization_params", None)
    )



