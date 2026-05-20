# Deep Learning CIFAR-100 Models

Public portfolio version of a Deep Learning coursework project on CIFAR-100. The project contains two complementary models under tight compute and parameter constraints:

- A compact image classifier with fewer than 100,000 trainable parameters.
- A class-conditional GAN with fewer than 1,000,000 trainable parameters.

The work received 82/100 in COMP3547 Deep Learning.

## Results

| Task | Model | Constraint | Reported Result |
| --- | --- | --- | --- |
| Classification | Depthwise-separable CNN | 97,828 parameters, 10,000 optimisation steps | 66.9% mean test accuracy across seeds, 67.1% with TTA |
| Generation | Conditional ResNet-style GAN with spectral normalisation and EMA | Under 1M parameters, 50,000 optimisation steps | FID 43.93 |

## Project Highlights

- Designed a low-parameter CIFAR-100 classifier using depthwise separable convolution blocks.
- Used augmentation and regularisation including random crop, horizontal flip, colour jitter, random erasing, label smoothing, dropout, AdamW, and OneCycle learning-rate scheduling.
- Built a class-conditional generator with conditional batch normalisation, residual upsampling blocks, projection discrimination, spectral normalisation, hinge loss, and exponential moving average sampling.
- Evaluated classification across multiple random seeds and generation quality with clean-FID.

## Repository Structure

```text
notebooks/
  classifier.ipynb       # Main classifier notebook with outputs
  generative.ipynb       # Main conditional GAN notebook with outputs
src/
  cifar100_classifier.py # Script export of the classifier notebook
  conditional_gan.py     # Script export of the generative notebook
figures/
  *.png                  # Selected architecture diagrams and generated samples
report/
  deep-learning-report.pdf
```

## Example Figures

Classifier training summary:

![Classification training curves](figures/classification-training-curves.png)

Conditional GAN samples:

![Conditional GAN samples](figures/gan-samples.png)

Latent interpolation:

![Latent interpolation](figures/latent-interpolations.png)

## Running

Create an environment with PyTorch and torchvision installed, then install the smaller dependencies:

```bash
pip install -r requirements.txt
```

The notebooks and scripts use `torchvision.datasets.CIFAR100(..., download=True)`, so CIFAR-100 is downloaded locally when run. The full dataset, generated image folders, training checkpoints, lecture material, assignment brief, and submission zip are intentionally excluded from this public version.

## Notes

The notebooks are the most faithful version of the submitted workflow. The files in `src/` are exported from those notebooks for easier code review; notebook-only commands have been converted or commented where needed.
