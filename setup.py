```python
from setuptools import setup, find_packages

setup(
    name="seisrock",                   # The name people will use to import it
    version="0.1.0",
    packages=find_packages(),           # Automatically finds your python package folder
    install_requires=[                  # Add external dependencies here
        'pylops>=2.5.0',
        'numpy>=2.0.0',
        'matplotlib>=3.9.1',
        'obspy>=1.4.2',
    ],
    author="Hazwan Hashim",
    description="Simple processing module for sorting and displaying seismic data in Python",
)
