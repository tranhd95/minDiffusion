from setuptools import setup

setup(name='minDiffusion',
      version='0.0.1',
      packages=['mindiffusion'],
      description='A minimal PyTorch DDPM, structured like minGPT',
      install_requires=['torch', 'torchvision', 'wandb'],
)
