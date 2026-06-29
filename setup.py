from setuptools import setup, find_packages

setup(
    name="citylearn-marl",
    version="0.1.0",
    description="MARL building energy optimization in CityLearn (PPO/IPPO/IPPO-SP/MAPPO)",
    packages=find_packages(include=["common", "common.*", "envs", "envs.*",
                                     "algos", "algos.*", "configs", "configs.*"]),
    python_requires=">=3.10",
)
