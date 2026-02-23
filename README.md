# Learning Probability Density Function using GAN

## Dataset
India Air Quality Dataset (NO₂ concentration used as feature)

The NO₂ values were extracted and used as the base random variable `x`.

---

## Objective

To learn the unknown probability density function (PDF) of a transformed variable using a Generative Adversarial Network (GAN) without assuming any parametric distribution.

---

## Step 1: Transformation

Each NO₂ value `x` was transformed using:

z = x + a_r * sin(b_r * x)

Where:

- r =102353006
  
Thus,

- a_r = 0.5 * (r mod 7) =0
- b_r = 0.3 * ((r mod 5) + 1) = 0.6

This nonlinear transformation increases distribution complexity and prevents simple parametric modeling.

---

## Step 2: GAN Architecture

A 1D Generative Adversarial Network (GAN) was implemented.

### Generator
- Input: 5D Gaussian noise (N(0,1))
- Dense(32, ReLU)
- Dense(64, ReLU)
- Dense(1, Sigmoid)

The sigmoid activation ensures output lies in [0,1] (matching MinMax scaling).

### Discriminator
- Dense(64, ReLU)
- Dense(32, ReLU)
- Dense(1, Sigmoid)

---

## Training Details

- Optimizer: Adam
- Learning rate: 0.0001
- Batch size: 64
- Epochs: 1000
- Loss: Binary Crossentropy
- Label smoothing used for stability (real labels = 0.9)

The discriminator distinguishes between:
- Real samples (z)
- Fake samples (G(noise))

The generator attempts to fool the discriminator.

---

## Step 3: PDF Approximation

After training:

- 10,000 samples were generated from the trained generator.
- Samples were inverse transformed to original scale.
- Kernel Density Estimation (KDE) was used to approximate the learned PDF.

The generated distribution was compared with the true transformed distribution.

---

## Observations

### Mode Coverage
The GAN successfully captured the primary mode of the transformed distribution. The peak of the generated distribution aligns closely with the real distribution.

### Training Stability
The generator and discriminator losses converged near equilibrium (~0.693), indicating stable adversarial training. Label smoothing improved stability and reduced mode collapse.

### Quality of Generated Distribution
The generated distribution approximates the real distribution reasonably well. Slight differences in variance and tail behavior are observed, but the overall density structure is learned effectively.

---

## Conclusion

This experiment demonstrates that a GAN can learn an unknown probability density function purely from data samples without assuming any parametric form (Gaussian, exponential, etc.).

The generator implicitly models the distribution of the transformed variable, validating GANs as powerful tools for non-parametric density estimation.
