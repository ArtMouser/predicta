import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class MultiLayerNN(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size, activation_function):
        super(MultiLayerNN, self).__init__()
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.output_size = output_size

        self.hidden_layers = nn.ModuleList()

        # First hidden layer
        self.hidden_layers.append(nn.Linear(self.input_size, self.hidden_sizes[0], device=device))

        # Subsequent hidden layers
        for i in range(1, len(self.hidden_sizes)):
            self.hidden_layers.append(nn.Linear(self.hidden_sizes[i - 1], self.hidden_sizes[i], device=device))

        # Output layer
        self.output_layer = nn.Linear(self.hidden_sizes[-1], self.output_size, device=device)
        
        # Activation function selection
        if activation_function == 'ReLU':
            self.af = nn.ReLU()
        elif activation_function == 'LeakyReLU':
            self.af = nn.LeakyReLU()
        elif activation_function == 'PReLU':
            self.af = nn.PReLU()
        elif activation_function == 'ELU':
            self.af = nn.ELU()
        elif activation_function == 'SELU':
            self.af = nn.SELU()
        elif activation_function == 'Tanh':
            self.af = nn.Tanh()
        elif activation_function == 'Softsign':
            self.af = nn.Softsign()
        else:
            raise ValueError(f"Unknown activation function: {activation_function}")

    def forward(self, x):
        for layer in self.hidden_layers:
            x = layer(x)
            x = self.af(x)
        x = self.output_layer(x)
        return x



