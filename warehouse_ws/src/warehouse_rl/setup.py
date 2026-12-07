from setuptools import find_packages, setup

package_name = 'warehouse_rl'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'requirements-rl.txt']),
        ('share/' + package_name + '/launch', ['launch/rl_inference.launch.py']),
    ],
    install_requires=['setuptools', 'numpy'],
    zip_safe=True,
    maintainer='Warehouse Robotics Team',
    maintainer_email='maintainer@example.com',
    license='Apache-2.0',
    entry_points={'console_scripts': [
        'train_ppo = warehouse_rl.train_ppo:main',
        'export_onnx = warehouse_rl.export_onnx:main',
        'isaac_sim_standalone = warehouse_rl.isaac_sim_standalone:main',
        'onnx_policy_node = warehouse_rl.onnx_policy_node:main',
    ]},
)
