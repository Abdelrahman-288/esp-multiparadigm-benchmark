from setuptools import setup, find_packages

setup(
    name="esp-continual-benchmark",
    version="0.1.0",
    description="Rigorous Continual Learning Benchmark on ESPset for Industrial Fault Diagnosis",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "numpy>=1.24.0,<2.0.0",
        "pandas>=2.0.0",
        "scipy>=1.10.0",
        "scikit-learn>=1.3.0",
        "imbalanced-learn>=0.11.0",
        "pyyaml>=6.0",
        "pyarrow>=14.0.0",
        "fastparquet>=2023.10.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "tqdm>=4.65.0",
        "tabulate>=0.9.0",
        "streamlit>=1.28.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "ruff>=0.1.0",
            "pre-commit>=3.5.0",
        ]
    },
)
