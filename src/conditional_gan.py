"""Conditional CIFAR-100 GAN exported from the coursework notebook.

This file is a script export of the public notebook. Jupyter/Colab-only magic commands are commented out.
"""

# %% Notebook cell 2
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import matplotlib.pyplot as plt
from IPython import display as disp

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

def set_seed(seed: int = 36) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def denorm(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp((x + 1) * 0.5, 0.0, 1.0)

set_seed(36)

# %% Notebook cell 4
# helper function to make getting another batch of data easier
def cycle(iterable):
    while True:
        for x in iterable:
            yield x

class_names = ['apple','aquarium_fish','baby','bear','beaver','bed','bee','beetle','bicycle','bottle','bowl','boy','bridge','bus','butterfly','camel','can','castle','caterpillar','cattle','chair','chimpanzee','clock','cloud','cockroach','couch','crab','crocodile','cup','dinosaur','dolphin','elephant','flatfish','forest','fox','girl','hamster','house','kangaroo','computer_keyboard','lamp','lawn_mower','leopard','lion','lizard','lobster','man','maple_tree','motorcycle','mountain','mouse','mushroom','oak_tree','orange','orchid','otter','palm_tree','pear','pickup_truck','pine_tree','plain','plate','poppy','porcupine','possum','rabbit','raccoon','ray','road','rocket','rose','sea','seal','shark','shrew','skunk','skyscraper','snail','snake','spider','squirrel','streetcar','sunflower','sweet_pepper','table','tank','telephone','television','tiger','tractor','train','trout','tulip','turtle','wardrobe','whale','willow_tree','wolf','woman','worm',]

cifar_transforms = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
])

train_loader = torch.utils.data.DataLoader(
    torchvision.datasets.CIFAR100('data', train=True, download=True, transform=cifar_transforms),
    batch_size=64, drop_last=True)

test_loader = torch.utils.data.DataLoader(
    torchvision.datasets.CIFAR100('data', train=False, download=True, transform=cifar_transforms),
    batch_size=64, drop_last=True)

train_iterator = iter(cycle(train_loader))
test_iterator = iter(cycle(test_loader))

print(f'> Size of training dataset {len(train_loader.dataset)}')
print(f'> Size of test dataset {len(test_loader.dataset)}')

# %% Notebook cell 6
plt.rcParams['figure.dpi'] = 120

x, t = next(train_iterator)
x, t = x.to(device), t.to(device)
x_vis = denorm(x)

grid = torchvision.utils.make_grid(x_vis[:64], nrow=8, padding=2)
plt.figure(figsize=(6, 6))
plt.axis("off")
plt.imshow(grid.permute(1, 2, 0).cpu().numpy())
plt.show()

# %% Notebook cell 8
# Small class-conditional SN-GAN (ResNet) for CIFAR-100
class ConditionalBatchNorm2d(nn.Module):
    def __init__(self, num_features, num_classes=None):
        super().__init__()
        self.num_features = num_features
        self.num_classes = num_classes
        self.bn = nn.BatchNorm2d(num_features, affine=False)
        if num_classes is not None:
            self.embed = nn.Embedding(num_classes, num_features * 2)
            self.embed.weight.data[:, :num_features].fill_(1.0)
            self.embed.weight.data[:, num_features:].zero_()
        else:
            self.embed = None

    def forward(self, x, y=None):
        h = self.bn(x)
        if self.num_classes is None:
            return h
        if y is None:
            raise ValueError("ConditionalBatchNorm2d requires labels when num_classes is set.")
        gamma, beta = self.embed(y).chunk(2, dim=1)
        gamma = gamma.view(-1, self.num_features, 1, 1)
        beta = beta.view(-1, self.num_features, 1, 1)
        return gamma * h + beta


class GenResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, num_classes=None):
        super().__init__()
        self.cbn1 = ConditionalBatchNorm2d(in_ch, num_classes)
        self.cbn2 = ConditionalBatchNorm2d(out_ch, num_classes)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.learnable_skip = in_ch != out_ch
        if self.learnable_skip:
            self.conv_skip = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x, y=None):
        h = F.relu(self.cbn1(x, y))
        h = F.interpolate(h, scale_factor=2, mode='nearest')
        h = self.conv1(h)
        h = F.relu(self.cbn2(h, y))
        h = self.conv2(h)
        skip = F.interpolate(x, scale_factor=2, mode='nearest')
        if self.learnable_skip:
            skip = self.conv_skip(skip)
        return h + skip


class DiscResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, downsample=True):
        super().__init__()
        self.conv1 = nn.utils.spectral_norm(nn.Conv2d(in_ch, out_ch, 3, padding=1))
        self.conv2 = nn.utils.spectral_norm(nn.Conv2d(out_ch, out_ch, 3, padding=1))
        self.downsample = downsample
        self.learnable_skip = downsample or (in_ch != out_ch)
        if self.learnable_skip:
            self.conv_skip = nn.utils.spectral_norm(nn.Conv2d(in_ch, out_ch, 1))

    def forward(self, x):
        h = F.relu(x)
        h = self.conv1(h)
        h = F.relu(h)
        h = self.conv2(h)
        if self.downsample:
            h = F.avg_pool2d(h, 2)
        skip = x
        if self.learnable_skip:
            skip = self.conv_skip(skip)
            if self.downsample:
                skip = F.avg_pool2d(skip, 2)
        return h + skip


class Generator(nn.Module):
    def __init__(self, z_dim=128, ch=24, num_classes=100):
        super().__init__()
        self.num_classes = num_classes
        self.linear = nn.Linear(z_dim, 4 * 4 * ch * 4)
        self.block1 = GenResBlock(ch * 4, ch * 4, num_classes)
        self.block2 = GenResBlock(ch * 4, ch * 2, num_classes)
        self.block3 = GenResBlock(ch * 2, ch, num_classes)
        self.bn_out = ConditionalBatchNorm2d(ch, num_classes)
        self.conv_out = nn.Conv2d(ch, 3, 3, padding=1)

    def forward(self, z, y=None):
        h = self.linear(z).view(-1, 4 * ch, 4, 4)
        h = self.block1(h, y)
        h = self.block2(h, y)
        h = self.block3(h, y)
        h = F.relu(self.bn_out(h, y))
        return torch.tanh(self.conv_out(h))


class Discriminator(nn.Module):
    def __init__(self, ch=24, num_classes=100):
        super().__init__()
        self.num_classes = num_classes
        self.block1 = DiscResBlock(3, ch, downsample=True)
        self.block2 = DiscResBlock(ch, ch * 2, downsample=True)
        self.block3 = DiscResBlock(ch * 2, ch * 4, downsample=True)
        self.conv_final = nn.utils.spectral_norm(nn.Conv2d(ch * 4, ch * 4, 3, padding=1))
        self.linear = nn.utils.spectral_norm(nn.Linear(ch * 4, 1))
        if num_classes is not None:
            self.embed = nn.utils.spectral_norm(nn.Embedding(num_classes, ch * 4))
        else:
            self.embed = None

    def forward(self, x, y=None):
        h = self.block1(x)
        h = self.block2(h)
        h = self.block3(h)
        h = self.conv_final(F.relu(h))
        h = torch.sum(h, dim=(2, 3))
        out = self.linear(F.relu(h)).squeeze(1)
        if self.embed is not None and y is not None:
            out += torch.sum(self.embed(y) * h, dim=1)
        return out


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name].mul_(self.decay).add_(param.data * (1.0 - self.decay))

    def apply_to(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                param.data.copy_(self.shadow[name])


def slerp(val, low, high, eps=1e-7):
    low_norm = low / (low.norm(dim=1, keepdim=True) + eps)
    high_norm = high / (high.norm(dim=1, keepdim=True) + eps)
    dot = (low_norm * high_norm).sum(1, keepdim=True).clamp(-1 + eps, 1 - eps)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)
    interp = torch.sin((1.0 - val) * omega) / sin_omega * low + torch.sin(val * omega) / sin_omega * high
    lerp = (1.0 - val) * low + val * high
    return torch.where(sin_omega > 1e-3, interp, lerp)


def d_hinge_loss(real_scores, fake_scores):
    return torch.mean(F.relu(1.0 - real_scores)) + torch.mean(F.relu(1.0 + fake_scores))


def g_hinge_loss(fake_scores):
    return -torch.mean(fake_scores)


z_dim = 128
ch = 27
num_classes = 100  # set to None to switch to unconditional GAN
lr = 3e-4
betas = (0.0, 0.9)
batch_size = train_loader.batch_size

G = Generator(z_dim=z_dim, ch=ch, num_classes=num_classes).to(device)
D = Discriminator(ch=ch, num_classes=num_classes).to(device)

optG = torch.optim.Adam(G.parameters(), lr=lr, betas=betas)
optD = torch.optim.Adam(D.parameters(), lr=lr, betas=betas)
emaG = EMA(G, decay=0.999)

g_params = count_params(G)
d_params = count_params(D)
total_params = g_params + d_params
print(f'> Generator parameters: {g_params}')
print(f'> Discriminator parameters: {d_params}')
print(f'> Total parameters: {total_params}')
if total_params > 1_000_000:
    raise ValueError("Parameter budget exceeded: total parameters > 1,000,000")

steps = 0

# %% Notebook cell 10
# keep within our optimisation step budget
while steps < 50000:
    G.train()
    D.train()
    d_loss_arr, g_loss_arr = [], []

    for _ in range(1000):
        if steps >= 50000:
            break

        x, t = next(train_iterator)
        x, t = x.to(device), t.to(device)

        # Discriminator update
        z = torch.randn(batch_size, z_dim, device=device)
        fake = G(z, t)
        real_scores = D(x, t)
        fake_scores = D(fake.detach(), t)
        d_loss = (F.relu(1.0 - real_scores) + F.relu(1.0 + fake_scores)).mean()
        optD.zero_grad()
        d_loss.backward()
        optD.step()

        # Generator update
        z = torch.randn(batch_size, z_dim, device=device)
        fake = G(z, t)
        fake_scores = D(fake, t)
        g_loss = -fake_scores.mean()
        optG.zero_grad()
        g_loss.backward()
        optG.step()

        emaG.update(G)
        d_loss_arr.append(d_loss.item())
        g_loss_arr.append(g_loss.item())
        steps += 1

    print(f'steps {steps}, d_loss: {np.mean(d_loss_arr):.4f}, g_loss: {np.mean(g_loss_arr):.4f}')

    # sample model and visualise results (ensure sampling does not use x)
    G.eval()
    D.eval()
    with torch.no_grad():
        z = torch.randn(batch_size, z_dim, device=device)
        y_sample = torch.randint(0, num_classes, (batch_size,), device=device) if num_classes is not None else None
        g_state = {k: v.clone() for k, v in G.state_dict().items()}
        emaG.apply_to(G)
        samples = denorm(G(z, y_sample)).cpu()
        plt.imshow(torchvision.utils.make_grid(samples).numpy().transpose(1, 2, 0), cmap=plt.cm.binary)
        plt.show()
        G.load_state_dict(g_state)
    disp.clear_output(wait=True)

# %% Notebook cell 12
import torch
import torchvision
import matplotlib.pyplot as plt
import torch.nn.functional as F


n_pairs = 8
t_steps = 8
alphas = torch.linspace(0, 1, t_steps, device=device).view(t_steps, 1)

use_fixed_y = False
fixed_y = torch.tensor([8, 13, 30, 31, 54, 70, 85, 95], device=device, dtype=torch.long)

sampling_temp = 1.0

z_list = []
y_list = [] if num_classes is not None else None
cos_list = []

for i in range(n_pairs):
    # Sample latent vectors without truncation to test full distribution coverage
    z0 = torch.randn(z_dim, device=device) * sampling_temp
    z1 = torch.randn(z_dim, device=device) * sampling_temp
    
    # Enforce low cosine similarity to ensure interpolation happens between distinct points
    max_tries = 20
    for _ in range(max_tries):
        cos = F.cosine_similarity(z0, z1, dim=0).item()
        if cos <= 0.2:
            break
        z0 = torch.randn(z_dim, device=device) * sampling_temp
        z1 = torch.randn(z_dim, device=device) * sampling_temp

    cos_list.append(F.cosine_similarity(z0, z1, dim=0).item())

    low  = z0.unsqueeze(0).repeat(t_steps, 1)
    high = z1.unsqueeze(0).repeat(t_steps, 1)
    
    z_list.append(slerp(alphas, low, high))

    
    if num_classes is not None:
        if use_fixed_y:
            yi = fixed_y[i].view(1)
        else:
            
            yi = torch.randint(0, num_classes, (1,), device=device)
        y_list.append(yi.repeat(t_steps))

# Concatenate all batches
z_interp = torch.cat(z_list, dim=0)
y_interp = torch.cat(y_list, dim=0) if y_list is not None else None

# Apply EMA weights for inference (improves generation quality)
g_state = {k: v.clone() for k, v in G.state_dict().items()}
emaG.apply_to(G)
G.eval()

with torch.no_grad():
    raw_output = G(z_interp, y_interp if num_classes is not None else None)
    samples = denorm(raw_output).cpu()

G.load_state_dict(g_state)

print(f"Cosine sim (row 1-8): {[round(c, 2) for c in cos_list]}")

plt.rcParams['figure.dpi'] = 150
plt.figure(figsize=(8, 8))
plt.axis("off")
grid = torchvision.utils.make_grid(samples, nrow=t_steps, padding=2, pad_value=1.0)
plt.imshow(grid.permute(1, 2, 0).numpy())
plt.title("Latent Interpolations (No Clamp, Random Classes)")
plt.show()

# %% Notebook cell 14
# %%capture
# !pip install clean-fid
import os
import shutil
from cleanfid import fid
from torchvision.utils import save_image

# %% Notebook cell 15
real_images_dir = 'real_images'
generated_images_dir = 'generated_images'
num_samples = 10000  # do not change

def setup_directory(directory):
    if os.path.exists(directory):
        shutil.rmtree(directory)
    os.makedirs(directory, exist_ok=True)

setup_directory(real_images_dir)
setup_directory(generated_images_dir)

# generate and save 10k model samples with EMA weights
g_state = {k: v.clone() for k, v in G.state_dict().items()}
emaG.apply_to(G)
G.eval()
with torch.no_grad():
    num_generated = 0
    while num_generated < num_samples:
        current_batch = min(batch_size, num_samples - num_generated)
        z = torch.randn(current_batch, z_dim, device=device)
        if num_classes is not None:
            start = num_generated % num_classes
            y = (torch.arange(current_batch, device=device) + start) % num_classes
        else:
            y = None
        samples_batch = denorm(G(z, y)).cpu()
        for image in samples_batch:
            if num_generated >= num_samples:
                break
            save_image(image, os.path.join(generated_images_dir, f"gen_img_{num_generated}.png"))
            num_generated += 1
G.load_state_dict(g_state)

# save 10k images from the CIFAR-100 test dataset
num_saved_real = 0
while num_saved_real < num_samples:
    real_samples_batch, _ = next(test_iterator)
    real_samples_batch = denorm(real_samples_batch).cpu()
    for image in real_samples_batch:
        if num_saved_real >= num_samples:
            break
        save_image(image, os.path.join(real_images_dir, f"real_img_{num_saved_real}.png"))
        num_saved_real += 1

# %% Notebook cell 16
# compute FID
score = fid.compute_fid(real_images_dir, generated_images_dir, mode="clean")
print(f"FID score: {score}")
