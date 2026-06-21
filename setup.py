from setuptools import setup, find_packages

setup(
    name="cast_net",
    version="0.1.0",
    description="CAST-Net: Context-Adaptive Spatio-Temporal Network for Urban Taxi Demand Prediction",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
)
