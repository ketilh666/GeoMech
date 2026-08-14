from setuptools import setup, find_packages

with open("requirements.txt") as f:
    required = f.read().splitlines()

setup(
    name='geomech',
    version='1.0',
    description='SOme fnctions for fault-stability analysis',
    author='KetilH',
    author_email='kehok@equinor.com',
    packages=['geomech'],  #same as name
    install_requires=[], # avoid reinstalling stuff
    # install_requires=required, #external packages as dependencies
    zip_safe=False,
)