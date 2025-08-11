from setuptools import setup, find_packages

VERSION = '0.0.1' 
DESCRIPTION = 'Deep Occupancy Modeling'
LONG_DESCRIPTION = 'A package for deep ecological occupancy modeling experiments.'

# Setting up
setup(
       # the name must match the folder name 'verysimplemodule'
        name="deep_occupancy", 
        version=VERSION,
        author="Timm Haucke",
        author_email="haucke@mit.edu",
        description=DESCRIPTION,
        long_description=LONG_DESCRIPTION,
        packages=find_packages(),
        install_requires=[],
        keywords=['python', 'jax', 'numpyro', 'biolith'],
        classifiers= [
            "Development Status :: 3 - Alpha",
            "Intended Audience :: Science/Research",
            "Programming Language :: Python :: 3",
        ]
)
