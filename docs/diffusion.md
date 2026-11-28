# From a denoising U-Net to a diffusion model

<p class="kicker">minDiffusion · stage 1 notes</p>

These notes explain DDPM before any code, and where a text condition goes in later. The example data is one bird from CUB-200-2011 at 64×64.

## 1. You already have the network

One encoder-decoder shape does four jobs. They differ in the input, the target and the noise levels. Most of all, they differ in what you keep at the end:

| job | input → target | skip connections | noise levels | loss | purpose: what you keep |
|---|---|---|---|---|---|
| segmentation | image → a class for each pixel | yes | none | cross-entropy, Dice | the output: the mask |
| autoencoder | image → the same image | no: with skips, the top skip only copies the input | none | MSE | the bottleneck: a compressed code of the image |
| denoising autoencoder (Vincent et al. 2008) | image + noise of one fixed size → the clean image | yes or no | one | MSE | the features, for other tasks |
| diffusion denoiser (DDPM, Ho et al. 2020) | noisy image xₜ **and t** → the noise in xₜ | yes | all, t = 1 … 1000 | MSE | the whole network: in a loop, it makes new images from pure noise |

![autoencoders](img/autoencoders.svg)

*Four jobs, one hourglass. A segmentation U-Net keeps its output, the mask. An autoencoder keeps the code in the middle. A denoising autoencoder keeps the features of its encoder. A diffusion U-Net keeps the whole network. In both U-Nets, the skips carry the details across.*<br>
<sub>purple: network layers (narrower: lower resolution); green: the code · the output pictures are illustrations, not outputs of trained models</sub>

Only the last job generates. The denoising autoencoder is the diffusion denoiser at one noise level. The choice of target (the clean image or the noise) does not change the model, because from xₜ and t, each one gives the other. Latent diffusion (Rombach et al. 2022) uses the second job: it runs the diffusion model on the code of a pretrained autoencoder, not on the pixels, so large images become cheap.

Why did the denoising autoencoder not become a generator earlier? Bengio et al. (2013) tried: they sampled with a chain of "add noise, denoise" steps. It worked on MNIST, but not on larger images. A network that trains at one noise level never sees inputs far from the data, so it cannot start from pure noise. The fix (Song & Ermon 2019; Ho et al. 2020): train one network on *all* noise levels, give it the level t as an input, and generate by going down the levels from pure noise.

![noise-levels](img/noise-levels.svg)

*One bird at six noise levels. A denoising autoencoder trains at one level; a diffusion model trains at all of them and samples from pure noise down to a clean image.*<br>
<sub>pink: denoising autoencoder; purple: diffusion model · t: noise level; T = 1000 steps</sub>

If you know BERT: BERT is a denoising autoencoder for text at one corruption level (15% of the tokens masked), and MAE does the same for image patches. Both learn representations and do not generate, for the same reason: they never see full corruption.

## 2. Training: the loss

You can make xₜ for any t in one step, without a chain:

```
xₜ = √ᾱₜ · x₀ + √(1 − ᾱₜ) · ε        ε = torch.randn_like(x₀)
```

ᾱₜ is the fraction of signal left at step t. It goes from 1 (clean) to almost 0 (pure noise), and a fixed schedule gives its values.

![training-step](img/training-step.svg)

*Training steps: each step picks a new random t and new random noise, mixes them with an image, lets the U-Net guess the noise, and compares the guess with the true noise.*<br>
<sub>blue: noise level; purple: trained network; green: guess; pink: loss and gradient · MSE: mean squared error over all pixels</sub>

```python
x0  = next(loader)                          # B×3×64×64, pixels scaled to [-1, 1]
t   = torch.randint(1, T + 1, (B,))         # a random noise level for each image
eps = torch.randn_like(x0)
xt  = abar[t].sqrt() * x0 + (1 - abar[t]).sqrt() * eps
loss = F.mse_loss(unet(xt, t), eps)         # predict the noise
loss.backward(); opt.step(); ema.update(unet)
```

That is the full training loop. Each image in a batch gets its own t, so one batch trains many noise levels.

<details class="explain"><summary>Why can you jump to step t, and which schedule?</summary>DDPM adds noise in small Gaussian steps, with βₜ from 0.0001 to 0.02. A chain of Gaussian steps is again a Gaussian, so xₜ has the closed form above, with ᾱₜ = (1 − β₁) · … · (1 − βₜ). With this linear schedule, a 64×64 image is almost pure noise at t ≈ 600 (see the bird above). The cosine schedule (Nichol & Dhariwal 2021) removes the signal more evenly. It is a one-line change.</details>

<details class="explain"><summary>Why predict the noise and not the clean image?</summary>The targets are interchangeable: from xₜ and t, the noise gives the clean image and the clean image gives the noise. Noise prediction gave the best samples in DDPM. The noise guess is also, up to a scale, the direction to the data that the old denoising autoencoders learned (the score), now at every noise level.</details>

<details class="explain"><summary>Where does this loss come from?</summary>DDPM starts from a variational bound on the log-likelihood, as a VAE does. The bound has one KL term for each step. Each term compares two Gaussians, so it becomes a weighted MSE on the noise. DDPM drops the weights, and the simple loss gives better samples.</details>

## 3. Sampling: generation is a loop

Start from pure noise, x₁₀₀₀ = torch.randn(B, 3, 64, 64), and apply this update for t = 1000, 999, …, 1. εθ(xₜ, t) is the noise guess of the U-Net, and z is fresh random noise:

```
xₜ₋₁ = (xₜ − βₜ / √(1 − ᾱₜ) · εθ(xₜ, t)) / √αₜ  +  √βₜ · z        αₜ = 1 − βₜ
```

![sampling-loop](img/sampling-loop.svg)

*Sampling: start from pure noise. At each step the U-Net guesses the noise, the update removes a part of the guess and adds a little fresh noise. Repeat from t = 1000 down to 1.*<br>
<sub>blue: image state; purple: network and loop; green: prediction and update · the exact weights of the update are in the text</sub>

```python
x = torch.randn(B, 3, 64, 64)
for t in range(T, 0, -1):
    eps = ema_unet(x, t)
    x = (x - beta[t] / (1 - abar[t]).sqrt() * eps) / alpha[t].sqrt()
    if t > 1:
        x = x + beta[t].sqrt() * torch.randn_like(x)
```

It is like the decode loop of an LLM: one forward pass for each step, and the output is the next input. But each pass refines all the pixels, and the number of steps is fixed.

<details class="explain"><summary>1000 forward passes are slow. Can you use fewer?</summary>Yes. DDIM (Song et al. 2021) uses the same trained network with a deterministic update and about 50 steps. Training does not fix the sampler.</details>

## 4. What changes in the network

Start from your segmentation U-Net. Its shape stays: a down path halves the resolution at each level (64² → 32² → 16² → 8²), an up path doubles it again, and skip connections concatenate the features of the same resolution.

| part | your segmentation U-Net | the DDPM U-Net | change |
|---|---|---|---|
| input | image, 3×64×64 | noisy image xₜ, 3×64×64, **and t** | required |
| block at each level | (conv 3×3, BatchNorm, ReLU) two times | res block: (GroupNorm, SiLU, conv 3×3) two times, plus a residual skip; t goes in between (the figure below) | required: t; recommended: the res block |
| down and up | max pool or stride-2 conv; upsample or transposed conv | the same | none |
| skip connections | concatenate down-path features at the same resolution | the same | none |
| normalization | BatchNorm | GroupNorm | recommended |
| output head | conv to one channel for each class, then sigmoid or softmax | conv to 3 channels (the noise has the shape of the image), no activation | required |
| loss | cross-entropy or Dice against the mask | MSE against the true noise | required |
| attention | none | self-attention at 16² (DDPM) | later |
| weights for sampling | the trained weights | an EMA of the trained weights | recommended |

A minimal DDPM needs the three required changes: the t input, the output head and the loss. The others can wait:

- **GroupNorm:** in a batch, every image has a different noise level, so batch statistics mix very different inputs.
- **EMA weights:** an exponential moving average of the weights (decay 0.9999) usually gives much better samples, for about five lines of code.
- **Self-attention:** it improves global consistency (the same colour on both wings), but DDPM trains without it.

![conditioning](img/conditioning.svg)

*One U-Net res block. The noise level t becomes a vector that sets a scale and a shift for each channel. In stage 2, a pooled text vector joins that vector, and the text token states go into cross-attention.*<br>
<sub>purple: U-Net layers; blue: noise level t (stage 1); amber: text condition (stage 2, dashed); green: operations · C × H × W: channels × height × width; GroupNorm: normalizes groups of channels for each image</sub>

In stage 1, only the solid paths exist. t becomes sin and cos features at many frequencies, and an MLP turns them into one vector. The same vector goes to every res block. The original DDPM adds it to the features. The scale and shift in the figure (Dhariwal & Nichol 2021) is a small upgrade.

## 5. Stage 2: text conditioning

The text goes in at two places, the dashed paths in the figure above:

1. **A pooled vector**, added to the time vector. It reaches every res block, so it is global: it can set the species or the colour, but not the position of a part.
2. **The token sequence, through cross-attention.** The queries are the H × W positions of the feature map, and the keys and the values are the text token states. Each position reads the tokens that it needs.

Your pooling work fits here: path 1 needs one vector from the sequence, and path 2 uses the full sequence. Usually the text encoder is frozen:

| text encoder | note |
|---|---|
| CLIP text encoder | trained against images; 77 tokens; the end token gives the pooled vector |
| T5 encoder | text only, a strong language model |
| decoder-only LLM | causal states; the choice of layer and of pooling matters |

**Classifier-free guidance** (Ho & Salimans 2021). Replace the caption with an empty caption for about 10% of the training images, so that one network learns both predictions. At sampling time, run it two times for each step and extrapolate:

```python
eps = eps_uncond + s * (eps_cond - eps_uncond)     # s ≈ 3 … 8; s = 1 is the plain conditional model
```

A larger s follows the text more closely and gives less variety. The data can stay the same: PokeAPI also gives each Pokémon its name, its types and short descriptions, which can become the captions.

## 6. Decisions for stage 1

| decision | first run | note |
|---|---|---|
| data | Pokémon Diamond/Pearl sprites from the PokeAPI sprites repo (493 images, 80×80 pixel art), transparent background made white | small: the model will partly memorize |
| T and schedule | 1000 steps, linear β from 0.0001 to 0.02 | cosine is a one-line change |
| target | the noise ε | as in DDPM |
| U-Net | your segmentation U-Net with res blocks: at each level one block of x + (GroupNorm, ReLU, conv 3×3) two times; 64, 128, 128 and 128 channels at 80², 40², 20² and 10²; self-attention at 20² and 10² | run 1 used plain (conv, BatchNorm, ReLU) blocks. Run 2 used GroupNorm without the residual path: each sample got a random colour. Run 4 (EMA, no attention) gave stable colours and sizes, but locally detailed blobs. Run 5 (+attention) improved global shapes and silhouettes (`loss 0.01397`) |
| t injection | add the t vector (plus an optional pooled text vector for Stage 2 CFG) to the features of each block | scale and shift and token cross-attention later |
| training | Adam, learning rate 2e-4, batch 64, 20 000 steps | DDPM also uses dropout 0.1 |
| weights for sampling | an EMA of the trained weights, decay 0.999 | runs 1 and 3 sampled from the trained weights: all samples of one checkpoint had the same colour and size, and the next checkpoint had a different one. DDPM uses decay 0.9999, for 800 000 steps |
| sampler | DDPM, 1000 steps | DDIM (50 steps) later, with the same trained network |

<p class="kicker">Bird picture: a Northern Cardinal from CUB-200-2011 (Wah et al. 2011), from the Hugging Face mirror bentrevett/caltech-ucsd-birds-200-2011, cropped to its box and resized to 64×64. The noise uses the DDPM linear schedule with a fixed seed.</p>
