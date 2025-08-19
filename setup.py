"""
Setup script for MAP Competition project.
"""
from setuptools import setup, find_packages
import os

# Read the README file
def read_readme():
    with open("README.md", "r", encoding="utf-8") as fh:
        return fh.read()

# Read requirements
def read_requirements():
    with open("requirements.txt", "r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip() and not line.startswith("#")]

# Read development requirements
def read_dev_requirements():
    dev_requirements_file = "requirements-dev.txt"
    if os.path.exists(dev_requirements_file):
        with open(dev_requirements_file, "r", encoding="utf-8") as fh:
            return [line.strip() for line in fh if line.strip() and not line.startswith("#")]
    return []

setup(
    name="map-competition",
    version="1.0.0",
    author="MAP Competition Team",
    author_email="team@map-competition.com",
    description="MAP - Charting Student Math Misunderstandings Competition",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/your-org/map-competition",
    project_urls={
        "Bug Tracker": "https://github.com/your-org/map-competition/issues",
        "Documentation": "https://github.com/your-org/map-competition/docs",
        "Competition": "https://kaggle.com/competitions/map-charting-student-math-misunderstandings",
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Education",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Information Analysis",
        "Topic :: Education",
    ],
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.9",
    install_requires=read_requirements(),
    extras_require={
        "dev": read_dev_requirements(),
        "gpu": [
            "torch>=1.9.0+cu111",  # CUDA 11.1
            "torchvision>=0.10.0+cu111",
            "torchaudio>=0.9.0+cu111",
        ],
        "full": [
            "wandb>=0.12.0",
            "optuna>=2.10.0",
            "mlflow>=1.20.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "map-train=src.models.train:main",
            "map-predict=src.models.predict:main",
            "map-evaluate=src.evaluation.evaluate:main",
            "map-health-check=src.monitoring.health_check:main",
            "map-security-scan=src.security.security_scanner:main",
        ],
    },
    include_package_data=True,
    package_data={
        "src": [
            "config/*.yaml",
            "config/*.json",
            "data/*.csv",
            "models/*.pkl",
        ],
    },
    zip_safe=False,
    keywords=[
        "machine-learning",
        "nlp",
        "education",
        "mathematics",
        "misconceptions",
        "kaggle",
        "competition",
    ],
)
