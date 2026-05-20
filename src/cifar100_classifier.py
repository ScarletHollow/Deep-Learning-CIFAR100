"""Lightweight CIFAR-100 classifier exported from the coursework notebook.

This file is a script export of the public notebook. Jupyter/Colab-only magic commands are commented out.
"""

# %% Notebook cell 2
import torch
print(torch.__version__)
print("cuda:", torch.cuda.is_available())
print("device:", torch.cuda.get_device_name(0))

# %% Notebook cell 3
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import matplotlib.pyplot as plt
from IPython import display as disp

def seed_everything(seed=48):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(48)

MEAN = (0.5071, 0.4865, 0.4409)
STD = (0.2673, 0.2564, 0.2762)

def denorm(img_tensor):
    mean = torch.tensor(MEAN, device=img_tensor.device).view(3, 1, 1)
    std = torch.tensor(STD, device=img_tensor.device).view(3, 1, 1)
    return torch.clamp(img_tensor * std + mean, 0.0, 1.0)

def mixup_batch(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha)
    perm = torch.randperm(x.size(0), device=x.device)
    x_mix = lam * x + (1 - lam) * x[perm]
    y_a = y
    y_b = y[perm]
    return x_mix, y_a, y_b, lam

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

CFG = {
    "LABEL_SMOOTH": 0.10,
    "USE_MIXUP": False,
    "MIXUP_ALPHA": 0.2,
    "USE_TTA": True,
    "COLORJITTER": dict(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05),
    "RANDOM_ERASE_P": 0.10,
    "WEIGHT_DECAY": 5e-4,
    "DROPOUT_P": 0.2,
}

# %% Notebook cell 5
# helper function to make getting another batch of data easier
def cycle(iterable):
    while True:
        for x in iterable:
            yield x

class_names = ['apple','aquarium_fish','baby','bear','beaver','bed','bee','beetle','bicycle','bottle','bowl','boy','bridge','bus','butterfly','camel','can','castle','caterpillar','cattle','chair','chimpanzee','clock','cloud','cockroach','couch','crab','crocodile','cup','dinosaur','dolphin','elephant','flatfish','forest','fox','girl','hamster','house','kangaroo','computer_keyboard','lamp','lawn_mower','leopard','lion','lizard','lobster','man','maple_tree','motorcycle','mountain','mouse','mushroom','oak_tree','orange','orchid','otter','palm_tree','pear','pickup_truck','pine_tree','plain','plate','poppy','porcupine','possum','rabbit','raccoon','ray','road','rocket','rose','sea','seal','shark','shrew','skunk','skyscraper','snail','snake','spider','squirrel','streetcar','sunflower','sweet_pepper','table','tank','telephone','television','tiger','tractor','train','trout','tulip','turtle','wardrobe','whale','willow_tree','wolf','woman','worm',]

train_transform = torchvision.transforms.Compose([
    torchvision.transforms.RandomCrop(32, padding=4),
    torchvision.transforms.RandomHorizontalFlip(),
    torchvision.transforms.ColorJitter(**CFG["COLORJITTER"]),
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(MEAN, STD),
    torchvision.transforms.RandomErasing(
        p=CFG["RANDOM_ERASE_P"],
        scale=(0.02, 0.2),
        ratio=(0.3, 3.3),
        value=0
    ),
])

test_transform = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(MEAN, STD),
])

num_workers = 2
pin_memory = device.type == 'cuda'
persistent_workers = num_workers > 0

train_loader = torch.utils.data.DataLoader(
    torchvision.datasets.CIFAR100('data', train=True, download=True, transform=train_transform),
    batch_size=512, drop_last=True, shuffle=True,
    num_workers=num_workers, pin_memory=pin_memory, persistent_workers=persistent_workers)

test_loader = torch.utils.data.DataLoader(
    torchvision.datasets.CIFAR100('data', train=False, download=True, transform=test_transform),
    batch_size=512, drop_last=False, shuffle=False,
    num_workers=num_workers, pin_memory=pin_memory, persistent_workers=persistent_workers)

train_iterator = iter(cycle(train_loader))
test_iterator = iter(cycle(test_loader))

print(f'> Size of training dataset {len(train_loader.dataset)}')
print(f'> Size of test dataset {len(test_loader.dataset)}')

# %% Notebook cell 7
plt.rcParams['figure.dpi'] = 70
plt.figure(figsize=(10,10))
for i in range(25):
    plt.subplot(5,5,i+1)
    plt.xticks([])
    plt.yticks([])
    img_t = test_loader.dataset[i][0]
    img = denorm(img_t).permute(1, 2, 0).numpy()
    plt.imshow(img)
    plt.xlabel(class_names[test_loader.dataset[i][1]])
plt.show()

# Augmented train batch preview
aug_images, aug_labels = next(iter(train_loader))
aug_images = denorm(aug_images).cpu()
aug_labels = aug_labels.cpu()
preview_count = min(16, aug_images.size(0))
cols = 4
rows = math.ceil(preview_count / cols)
plt.figure(figsize=(8,8))
plt.suptitle('Augmented train batch preview', y=0.92)
for i in range(preview_count):
    plt.subplot(rows, cols, i+1)
    plt.xticks([])
    plt.yticks([])
    img = aug_images[i].permute(1, 2, 0).numpy()
    plt.imshow(img)
    plt.xlabel(class_names[aug_labels[i]])
plt.show()

# %% Notebook cell 9
class DepthwiseSeparableBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        self.features = nn.Sequential(
            DepthwiseSeparableBlock(48, 96, stride=2),
            DepthwiseSeparableBlock(96, 96, stride=1),
            DepthwiseSeparableBlock(96, 128, stride=2),
            DepthwiseSeparableBlock(128, 128, stride=1),
            DepthwiseSeparableBlock(128, 128, stride=1),
            DepthwiseSeparableBlock(128, 128, stride=1),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(p=CFG["DROPOUT_P"]),
            nn.Linear(128, 100),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.features(x)
        x = self.head(x)
        return x

N = Model().to(device)

# print the number of parameters - this should be included in your report
print(f'> Number of parameters {len(torch.nn.utils.parameters_to_vector(N.parameters()))}')

if len(torch.nn.utils.parameters_to_vector(N.parameters())) > 100000:
    print("> Warning: you have gone over your parameter budget and will have a grade penalty!")

# initialise the optimiser and scheduler
optimiser = torch.optim.SGD(N.parameters(), lr=0.1, momentum=0.9, nesterov=True, weight_decay=CFG["WEIGHT_DECAY"])
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimiser,
    max_lr=0.20,
    total_steps=10000,
    pct_start=0.1,
    anneal_strategy='cos',
    div_factor=10.0,
    final_div_factor=100.0
)

plot_data = []
steps = 0

# %% Notebook cell 11
# keep within our optimisation step budget
while (steps < 10000):

    # arrays for metrics
    train_loss_arr = np.zeros(0)
    train_acc_arr = np.zeros(0)
    test_acc_arr = np.zeros(0)

    USE_MIXUP = CFG["USE_MIXUP"]

    N.train()
    # iterate through some of the train dateset
    for i in range(1000):
        x,t = next(train_iterator)
        x,t = x.to(device), t.to(device)

        optimiser.zero_grad()

        if USE_MIXUP:
            x_mix, t_a, t_b, lam = mixup_batch(x, t, alpha=CFG["MIXUP_ALPHA"])
            p = N(x_mix)
            loss = lam * F.cross_entropy(p, t_a, label_smoothing=CFG["LABEL_SMOOTH"]) + \
                   (1 - lam) * F.cross_entropy(p, t_b, label_smoothing=CFG["LABEL_SMOOTH"])
            pred = p.argmax(dim=1, keepdim=True)
            acc_a = pred.eq(t_a.view_as(pred)).float().mean().item()
            acc_b = pred.eq(t_b.view_as(pred)).float().mean().item()
            acc = lam * acc_a + (1 - lam) * acc_b
        else:
            p = N(x)
            loss = F.cross_entropy(p, t, label_smoothing=CFG["LABEL_SMOOTH"])
            pred = p.argmax(dim=1, keepdim=True)
            acc = pred.eq(t.view_as(pred)).float().mean().item()

        loss.backward()
        optimiser.step()
        if 'scheduler' in globals() and scheduler is not None:
            scheduler.step()
        steps += 1

        train_loss_arr = np.append(train_loss_arr, loss.cpu().data)
        train_acc_arr = np.append(train_acc_arr, acc)

    # iterate over the entire test dataset
    N.eval()
    with torch.no_grad():
        for x, t in test_loader:
            x, t = x.to(device), t.to(device)
            if CFG["USE_TTA"]:
                logits1 = N(x)
                logits2 = N(torch.flip(x, dims=[3]))
                p = (logits1 + logits2) / 2
            else:
                p = N(x)
            loss = torch.nn.functional.cross_entropy(p, t)
            pred = p.argmax(dim=1, keepdim=True)
            test_acc_arr = np.append(test_acc_arr, pred.data.eq(t.view_as(pred)).float().mean().item())

    # print your loss and accuracy data - include this in the final report
    print('steps: {:.2f}, train loss: {:.3f}, train acc: {:.3f}±{:.3f}, test acc: {:.3f}±{:.3f}'.format(
        steps, train_loss_arr.mean(),train_acc_arr.mean(),train_acc_arr.std(),test_acc_arr.mean(),test_acc_arr.std()))

    # plot your accuracy graph - add a graph like this in your final report
    train_mean = np.asarray(train_acc_arr, dtype=float).mean()
    train_std = np.asarray(train_acc_arr, dtype=float).std()
    test_mean = np.asarray(test_acc_arr, dtype=float).mean()
    test_std = np.asarray(test_acc_arr, dtype=float).std()

    plot_data.append([steps, train_mean, train_std, test_mean, test_std])

    steps_arr = np.asarray([row[0] for row in plot_data], dtype=float)
    train_mean_arr = np.asarray([row[1] for row in plot_data], dtype=float)
    train_std_arr = np.asarray([row[2] for row in plot_data], dtype=float)
    test_mean_arr = np.asarray([row[3] for row in plot_data], dtype=float)
    test_std_arr = np.asarray([row[4] for row in plot_data], dtype=float)

    plt.figure()
    plt.plot(steps_arr, train_mean_arr, '-', color='tab:grey', label="Train accuracy")
    plt.fill_between(steps_arr, train_mean_arr - train_std_arr, train_mean_arr + train_std_arr, alpha=0.2, color='tab:grey')
    plt.plot(steps_arr, test_mean_arr, '-', color='tab:purple', label="Test accuracy")
    plt.fill_between(steps_arr, test_mean_arr - test_std_arr, test_mean_arr + test_std_arr, alpha=0.2, color='tab:purple')
    plt.xlabel('Steps')
    plt.ylabel('Accuracy')
    plt.legend(loc="upper left")
    plt.show()
    disp.clear_output(wait=True)

# %% Notebook cell 13
def plot_image(i, predictions_array, true_label, img):
    predictions_array, true_label, img = predictions_array[i], true_label[i], img[i]
    plt.grid(False)
    plt.xticks([])
    plt.yticks([])
    img = np.array(img)
    if img.ndim == 3 and img.shape[0] == 3:
        img = np.transpose(img, (1, 2, 0))
    img = img * np.array(STD) + np.array(MEAN)
    img = np.clip(img, 0.0, 1.0)
    plt.imshow(img)

    predicted_label = np.argmax(predictions_array)
    color = '#335599' if predicted_label == true_label else '#ee4433'

    plt.xlabel("{} {:2.0f}% ({})".format(class_names[predicted_label],
                                  100*np.max(predictions_array),
                                  class_names[true_label]),
                                  color=color)

def plot_value_array(i, predictions_array, true_label):
    predictions_array, true_label = predictions_array[i], true_label[i]
    plt.grid(False)
    plt.xticks([])
    plt.yticks([])
    thisplot = plt.bar(range(100), predictions_array, color="#777777")
    plt.ylim([0, 1])
    predicted_label = np.argmax(predictions_array)

    thisplot[predicted_label].set_color('#ee4433')
    thisplot[true_label].set_color('#335599')

test_images, test_labels = next(test_iterator)
test_images, test_labels = test_images.to(device), test_labels.to(device)
N.eval()
with torch.no_grad():
    if CFG["USE_TTA"]:
        logits1 = N(test_images)
        logits2 = N(torch.flip(test_images, dims=[3]))
        logits = (logits1 + logits2) / 2
    else:
        logits = N(test_images)

    test_preds = torch.softmax(logits, dim=1).cpu().numpy()
num_rows = 8
num_cols = 4
num_images = num_rows*num_cols
plt.figure(figsize=(2*2*num_cols, 2*num_rows))
for i in range(num_images):
    plt.subplot(num_rows, 2*num_cols, 2*i+1)
    plot_image(i, test_preds, test_labels.cpu().numpy(), test_images.cpu().numpy()) # Used .numpy() here
    plt.subplot(num_rows, 2*num_cols, 2*i+2)
    plot_value_array(i, test_preds, test_labels.cpu().numpy())
