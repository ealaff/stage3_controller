from setuptools import find_packages, setup

setup(
    name='stage3_hybrid', version='0.1.0', packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/stage3_hybrid']),
        ('share/stage3_hybrid', ['package.xml', 'README.md', 'LICENSE']),
    ],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='F1TENTH team', maintainer_email='team@example.com',
    description='Sensor-only exploration and wall-aware adaptive racing pursuit.',
    license='MIT',
    entry_points={'console_scripts': ['controller = stage3_hybrid.controller:main']},
)
