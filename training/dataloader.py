import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

# gradient computation etc. not efficient for whole data set
# -> divide dataset into small batches

'''
# training loop
for epoch in range(num_epochs):
    # loop over all batches
    for i in range(total_batches):
        batch_x, batch_y = ...
'''

# epoch = one forward and backward pass of ALL training samples
# batch_size = number of training samples used in one forward/backward pass
# number of iterations = number of passes, each pass (forward+backward) using [batch_size] number of sampes
# e.g : 100 samples, batch_size=20 -> 100/20=5 iterations for 1 epoch

# --> DataLoader can do the batch computation for us

# Implement a custom Dataset:
# inherit Dataset
# implement __init__ , __getitem__ , and __len__
def eui_from_cooling_heating(cooling, heating):
    eui = cooling.add(heating)
    return eui

def loadData(filePath, device, predict_eui, use_shade_size_and_csr, use_sky_exposure, use_sky_view, normalize, normalization_params=None):
    dataset = MyDataset(filePath, device, predict_eui, use_shade_size_and_csr, use_sky_exposure, use_sky_view, normalize, normalization_params)
    return dataset

def side_iteration(startIndex, group, sides):
    if "n" in sides:
        group.append(startIndex)
    if "w" in sides:
        group.append(startIndex + 1)
    if "s" in sides:
        group.append(startIndex + 2)
    if "e" in sides:
        group.append(startIndex + 3)

class MyDataset(Dataset):
    def __init__(self, filePath, device, predict_eui, use_shade_size_and_csr, use_sky_exposure, use_sky_view, normalize, normalization_params=None):
        # Initialize data, download, etc.
        # read with numpy or pandas
        xy = np.loadtxt(filePath, delimiter=',', dtype=np.float32, skiprows=1)
        self.n_samples = xy.shape[0]

        dataset = filePath.split("/")
        dataset = dataset[-1].split("_")
        sides = dataset[2]

        # here the first column is the class label, the rest are the features
        group = [0,1,2,3]

        side_iteration(4, group, sides) #add wwr

        if use_shade_size_and_csr:
            side_iteration(8, group, sides)
            side_iteration(12, group, sides)

        if use_sky_exposure:
            side_iteration(16, group, sides)

        if use_sky_view:
            side_iteration(20, group, sides)
        
        side_iteration(24, group, sides) #add adiabatic

        self.x_data = torch.tensor(xy[:, group], device=device) # size [n_samples, n_features]

        # Apply normalization if required
        if normalize:
            if normalization_params is None:
                # During training, compute mean and std
                self.x_mean = self.x_data.mean(dim=0)
                self.x_std = self.x_data.std(dim=0)
            else:
                # Check if dimensions match
                if normalization_params['x_mean'].shape[0] != self.x_data.shape[1]:
                    print(f"Warning: Normalization parameters dimension mismatch. Expected {self.x_data.shape[1]} features, got {normalization_params['x_mean'].shape[0]}")
                    print("Please ensure feature flags (use_shade_size_and_csr, use_sky_exposure, use_sky_view) match between training and testing")
                    #raise ValueError("Normalization parameters dimension mismatch")
                
                # During testing, use provided mean and std
                self.x_mean = normalization_params['x_mean']
                self.x_std = normalization_params['x_std']
            
            self.x_std[self.x_std == 0] = 1
            self.x_data = (self.x_data - self.x_mean) / self.x_std

            # Handle zero standard deviation to avoid division by zero
            self.x_data = torch.where(torch.isnan(self.x_data), torch.zeros_like(self.x_data), self.x_data)

        if predict_eui:
            self.y_data = eui_from_cooling_heating(torch.tensor(xy[:, [30]], device=device),  torch.tensor(xy[:, [31]], device=device))
        else:
            self.y_data = torch.tensor(xy[:, [33]], device=device)  # pct_neutral

        # Normalize targets if needed
        if normalize:
            if normalization_params is None:
                # During training, compute mean and std
                self.y_mean = self.y_data.mean(dim=0)
                self.y_std = self.y_data.std(dim=0)
            else:
                # During testing, use provided mean and std
                self.y_mean = normalization_params['y_mean']
                self.y_std = normalization_params['y_std']
            
            self.y_std[self.y_std == 0] = 1
            self.y_data = (self.y_data - self.y_mean) / self.y_std

            self.y_data = torch.where(torch.isnan(self.y_data), torch.zeros_like(self.y_data), self.y_data)

    # support indexing such that dataset[i] can be used to get i-th sample
    def __getitem__(self, index):
        return self.x_data[index], self.y_data[index]

    # we can call len(dataset) to return the size
    def __len__(self):
        return self.n_samples


def loadDataForXGBoost(filePath, predict_eui, use_shade_size_and_csr, use_sky_exposure, use_sky_view, normalize):
    # Similar to the existing loadData function but returns numpy arrays
    xy = np.loadtxt(filePath, delimiter=',', dtype=np.float32, skiprows=1)
    sides = filePath.split("/")[-1].split("_")[2]
    group = [0, 1, 2, 3]  # width, length, height, rotation

    side_iteration(4, group, sides)  # WWR

    if use_shade_size_and_csr:
        side_iteration(8, group, sides)
        side_iteration(12, group, sides)

    if use_sky_exposure:
        side_iteration(16, group, sides)

    if use_sky_view:
        side_iteration(20, group, sides)

    side_iteration(24, group, sides)  # Adiabatic walls

    X = xy[:, group]
    y = xy[:, [33]] if not predict_eui else xy[:, [30]] + xy[:, [31]]

    if normalize:
        X_mean = X.mean(axis=0)
        X_std = X.std(axis=0)
        X_std[X_std == 0] = 1  # Avoid division by zero
        X = (X - X_mean) / X_std

        y_mean = y.mean()
        y_std = y.std()
        if y_std == 0:
            y_std = 1
        y = (y - y_mean) / y_std

    return {'X': X, 'y': y}

'''
# Load whole dataset with DataLoader
# shuffle: shuffle data, good for training
# num_workers: faster loading with multiple subprocesses
# !!! IF YOU GET AN ERROR DURING LOADING, SET num_workers TO 0 !!!
train_loader = DataLoader(dataset=dataset,
                          batch_size=4,
                          shuffle=True,
                          num_workers=2)

# convert to an iterator and look at one random sample
dataiter = iter(train_loader)
data = next(dataiter)
features, labels = data
print(features, labels)

# Dummy Training loop
num_epochs = 2
total_samples = len(dataset)
n_iterations = math.ceil(total_samples/4)
print(total_samples, n_iterations)
for epoch in range(num_epochs):
    for i, (inputs, labels) in enumerate(train_loader):
        
        # here: 178 samples, batch_size = 4, n_iters=178/4=44.5 -> 45 iterations
        # Run your training process
        if (i+1) % 5 == 0:
            print(f'Epoch: {epoch+1}/{num_epochs}, Step {i+1}/{n_iterations}| Inputs {inputs.shape} | Labels {labels.shape}')

# some famous datasets are available in torchvision.datasets
# e.g. MNIST, Fashion-MNIST, CIFAR10, COCO

train_dataset = torchvision.datasets.MNIST(root='./data', 
                                           train=True, 
                                           transform=torchvision.transforms.ToTensor(),  
                                           download=True)

train_loader = DataLoader(dataset=train_dataset, 
                                           batch_size=3, 
                                           shuffle=True)

# look at one random sample
dataiter = iter(train_loader)
data = next(dataiter)
inputs, targets = data
print(inputs.shape, targets.shape)
'''